import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.datasets import load_breast_cancer, load_wine, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

SEED = 42

DATASETS = {
    "Breast Cancer": load_breast_cancer,
    "Wine": load_wine,
    "Digits": load_digits,
}

def get_builtin(name):
    bunch = DATASETS[name]()
    return pd.DataFrame(bunch.data, columns=bunch.feature_names).assign(target=bunch.target)

def validate_frame(df):
    if df.shape[1] < 2:
        raise ValueError("CSV must contain at least one feature column and one target column.")
    if len(df) < 20:
        raise ValueError("Please provide at least 20 rows.")
    y = df.iloc[:, -1]
    X = df.iloc[:, :-1]
    non_numeric = X.select_dtypes(exclude=np.number).columns.tolist()
    if non_numeric:
        raise ValueError(f"All feature columns must be numeric. Non-numeric: {non_numeric}")
    if y.isna().any():
        raise ValueError("The target column contains missing values.")
    if y.nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")
    if y.value_counts().min() < 2:
        raise ValueError("Each class needs at least two samples for a stratified split.")
    return X.astype(float), y

def make_model(name):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Gaussian Naive Bayes": GaussianNB(),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    }
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", models[name]),
    ])

def classification_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision (macro)": float(p),
        "Recall (macro)": float(r),
        "F1 (macro)": float(f),
    }

def probabilities_for(model, X, classes):
    if not hasattr(model, "predict_proba"):
        return None
    proba = model.predict_proba(X)
    model_classes = model.named_steps["model"].classes_
    aligned = np.zeros((len(X), len(classes)), dtype=float)
    for j, c in enumerate(model_classes):
        aligned[:, np.where(classes == c)[0][0]] = proba[:, j]
    return aligned

def calibration_metrics(y_true, proba, classes, bins=10):
    if proba is None:
        return {}, pd.DataFrame()
    pred = classes[np.argmax(proba, axis=1)]
    conf = np.max(proba, axis=1)
    correct = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            acc_bin = float(correct[mask].mean())
            conf_bin = float(conf[mask].mean())
            ece += mask.mean() * abs(acc_bin - conf_bin)
            rows.append({"Bin": f"{lo:.1f}–{hi:.1f}", "Count": int(mask.sum()),
                         "Accuracy": acc_bin, "Confidence": conf_bin})
    y_idx = np.searchsorted(classes, np.asarray(y_true))
    onehot = np.eye(len(classes))[y_idx]
    brier = float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))
    wrong = pred != np.asarray(y_true)
    conf_wrong = float(conf[wrong].mean()) if wrong.any() else np.nan
    metrics = {
        "ECE": float(ece),
        "Brier score": brier,
        "Mean confidence": float(conf.mean()),
        "Over-confidence gap": float(conf.mean() - correct.mean()),
        "Confidence on errors": conf_wrong,
        "High-confidence error share": float(((conf >= .9) & wrong).sum() / wrong.sum()) if wrong.any() else 0.0,
    }
    return metrics, pd.DataFrame(rows)

def _safe_predict(model, X):
    return model.predict(X)

def robustness_sweep(model, X_test, y_test, clean_f1, repetitions=5):
    rows = []
    X = np.asarray(X_test, dtype=float)
    std = np.nanstd(X, axis=0)
    std = np.where((std == 0) | ~np.isfinite(std), 1.0, std)

    conditions = [
        ("Gaussian noise", [0.1, 0.25, 0.5, 1.0]),
        ("Missing values", [0.05, 0.10, 0.20, 0.30]),
        ("Feature shift", [0.25, 0.5, 1.0]),
    ]
    for kind, levels in conditions:
        for level in levels:
            scores = []
            for rep in range(repetitions):
                local = np.random.default_rng(SEED + rep + int(level * 1000))
                perturbed = X.copy()
                if kind == "Gaussian noise":
                    perturbed += local.normal(0, level * std, size=perturbed.shape)
                elif kind == "Missing values":
                    mask = local.random(perturbed.shape) < level
                    perturbed[mask] = np.nan
                else:
                    perturbed += level * std
                try:
                    pred = _safe_predict(model, perturbed)
                    _, _, f, _ = precision_recall_fscore_support(
                        y_test, pred, average="macro", zero_division=0
                    )
                    scores.append(float(f))
                except Exception:
                    scores.append(np.nan)
            mean_f1 = float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan
            rows.append({
                "Test": kind, "Severity": level, "F1": mean_f1,
                "F1 retention": mean_f1 / clean_f1 if clean_f1 > 0 and np.isfinite(mean_f1) else np.nan,
                "Repetitions": repetitions
            })
    return pd.DataFrame(rows)

def psi(expected, actual, bins=10):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 2 or len(actual) < 2:
        return np.nan
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        lo, hi = expected.min() - 1e-9, expected.max() + 1e-9
        quantiles = np.linspace(lo, hi, bins + 1)
    e, _ = np.histogram(expected, bins=quantiles)
    a, _ = np.histogram(actual, bins=quantiles)
    e = np.clip(e / max(e.sum(), 1), 1e-6, None)
    a = np.clip(a / max(a.sum(), 1), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))

def drift_analysis(X_train, X_reference, alpha=0.05):
    rows = []
    n_features = X_train.shape[1]
    corrected_alpha = alpha / max(n_features, 1)
    for col in X_train.columns:
        a = X_train[col].dropna().to_numpy()
        b = X_reference[col].dropna().to_numpy()
        if len(a) < 2 or len(b) < 2:
            continue
        stat, pval = ks_2samp(a, b)
        rows.append({
            "Feature": str(col), "KS statistic": float(stat),
            "p-value": float(pval), "Bonferroni threshold": corrected_alpha,
            "KS drift": bool(pval < corrected_alpha),
            "PSI": psi(a, b)
        })
    result = pd.DataFrame(rows)
    if result.empty:
        return result, {"Features flagged": 0, "Mean PSI": np.nan, "Drift warning": False}
    mean_psi = float(result["PSI"].mean())
    flagged = int(result["KS drift"].sum())
    warning = bool(flagged > 0 or mean_psi > 0.25)
    return result, {"Features flagged": flagged, "Mean PSI": mean_psi, "Drift warning": warning}

def error_analysis(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    rows = []
    for i, actual in enumerate(classes):
        for j, predicted in enumerate(classes):
            if i != j and cm[i, j] > 0:
                rows.append({"Actual class": str(actual), "Predicted class": str(predicted),
                             "Count": int(cm[i, j])})
    pairs = pd.DataFrame(rows)
    if not pairs.empty:
        pairs = pairs.sort_values("Count", ascending=False).head(10)
    per_class = []
    for i, cls in enumerate(classes):
        denom = cm[i].sum()
        per_class.append({"Class": str(cls), "Recall": float(cm[i, i] / denom) if denom else np.nan,
                          "Support": int(denom)})
    return cm, pairs, pd.DataFrame(per_class)

def audit_model(name, model, X_train, y_train, X_test, y_test, repetitions=5):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    classes = np.unique(y_train)
    performance = classification_metrics(y_test, pred)
    proba = probabilities_for(model, X_test, classes)
    calibration, reliability = calibration_metrics(y_test, proba, classes)
    robustness = robustness_sweep(model, X_test, y_test, performance["F1 (macro)"], repetitions)
    drift_table, drift_summary = drift_analysis(X_train, X_test)
    cm, confusion_pairs, per_class = error_analysis(y_test, pred, classes)

    retention = robustness["F1 retention"].replace([np.inf, -np.inf], np.nan).dropna()
    robustness_component = float(np.clip(retention.mean(), 0, 1)) if len(retention) else np.nan
    calibration_component = float(1 - np.clip(calibration.get("ECE", np.nan), 0, 1))
    shift_component = float(1 - np.clip(drift_summary["Mean PSI"], 0, 1)) if np.isfinite(drift_summary["Mean PSI"]) else np.nan
    components = {
        "F1": performance["F1 (macro)"],
        "Calibration": calibration_component,
        "Robustness": robustness_component,
        "Shift stability": shift_component,
    }
    weights = {"F1": .35, "Calibration": .20, "Robustness": .30, "Shift stability": .15}
    available = [(components[k], weights[k]) for k in components if np.isfinite(components[k])]
    score = 100 * sum(v * w for v, w in available) / sum(w for _, w in available) if available else np.nan

    return {
        "name": name, "model": model, "predictions": pred, "probabilities": proba,
        "classes": classes, "performance": performance, "calibration": calibration,
        "reliability": reliability, "robustness": robustness,
        "drift_table": drift_table, "drift_summary": drift_summary,
        "confusion_matrix": cm, "confusion_pairs": confusion_pairs,
        "per_class": per_class, "score": float(score),
        "score_components": components, "score_weights": weights,
    }
