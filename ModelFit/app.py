import json
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay
import modelfit as mf

st.set_page_config(page_title="ModelFit", page_icon="🧪", layout="wide")

st.markdown("""
<style>
:root { --ink:#18212f; --muted:#64748b; --accent:#16a085; }
.block-container {padding-top: 1.5rem; max-width: 1450px;}
.hero {padding: 1.35rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#174f57); color:white; margin-bottom:1.2rem;}
.hero h1 {font-size:2.1rem; margin:0 0 .25rem 0; color:white;}
.hero p {color:#d7e8eb; margin:0;}
div[data-testid="stMetric"] {
  background: #16202c;
  border: 1px solid #2b3a4a;
  padding: 14px;
  border-radius: 12px;
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
  color: #f1f5f9 !important;
}
</style>
<div class="hero">
<h1>ModelFit</h1>
<p>Machine-learning model reliability assessment · Local evaluation workspace</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("ModelFit")
page = st.sidebar.radio("Workspace", ["Overview", "Upload & Train", "Run Tests", "Results", "Report"])
st.sidebar.caption("Local prototype · Tabular classification")

if "trained" not in st.session_state:
    st.session_state.trained = {}
if "results" not in st.session_state:
    st.session_state.results = {}
if "dataset_info" not in st.session_state:
    st.session_state.dataset_info = None

def clear_audit():
    st.session_state.trained = {}
    st.session_state.results = {}

if page == "Overview":
    st.title("Model reliability, beyond accuracy")
    st.write("ModelFit brings predictive performance, probability calibration, robustness checks, drift indicators and error analysis into one repeatable workflow.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Evaluation dimensions", "5")
    c2.metric("Built-in datasets", "3")
    c3.metric("Supported classifiers", "5")
    st.subheader("How it works")
    st.markdown("""
1. **Upload & Train:** choose a built-in dataset or upload a labelled CSV. The last column is treated as the target.
2. **Run Tests:** execute controlled perturbations with fixed random seeds and repeated runs.
3. **Results:** inspect predictive performance, confidence calibration, robustness, drift and errors.
4. **Report:** download a JSON audit record and CSV summary.
    """)
    st.info("This prototype evaluates tabular classification models. It is an assessment aid, not a certification of safety or universal reliability.")
    st.caption("Start in **Upload & Train** from the sidebar.")

elif page == "Upload & Train":
    st.title("01 · Upload dataset & train models")
    st.write("Select a built-in dataset or upload a CSV. For uploaded data, the final column must contain the class label; all feature columns must be numeric.")
    source = st.radio("Dataset source", ["Built-in dataset", "Upload CSV"], horizontal=True)
    if source == "Built-in dataset":
        dataset_name = st.selectbox("Choose dataset", list(mf.DATASETS.keys()))
        df = mf.get_builtin(dataset_name)
        st.session_state.dataset_info = dataset_name
    else:
        file = st.file_uploader("Upload labelled CSV", type=["csv"])
        if file is None:
            st.info("Upload a CSV to continue.")
            st.stop()
        try:
            df = pd.read_csv(file)
            st.session_state.dataset_info = file.name
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()
    st.subheader("Dataset preview")
    st.dataframe(df.head(8), use_container_width=True)
    try:
        X, y = mf.validate_frame(df)
    except Exception as e:
        st.error(str(e))
        st.stop()
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Features", X.shape[1])
    c.metric("Classes", y.nunique())
    st.caption(f"Target column: **{df.columns[-1]}** · Stratified 70/30 split · Random seed 42")
    models = ["Logistic Regression", "Gaussian Naive Bayes", "KNN (k=5)", "SVM (RBF)", "Random Forest"]
    selected = st.multiselect("Select classifiers", models, default=models)
    if st.button("Train selected models", type="primary", disabled=not selected):
        try:
            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=0.30, random_state=mf.SEED, stratify=y
            )
            clear_audit()
            st.session_state.split = (Xtr, Xte, ytr, yte)
            st.session_state.feature_names = list(X.columns)
            st.session_state.target_name = str(df.columns[-1])
            st.session_state.dataset_info = st.session_state.dataset_info
            st.session_state.trained = {name: mf.make_model(name) for name in selected}
            st.success(f"Prepared {len(selected)} model(s). Open Run Tests to execute the reliability audit.")
            st.rerun()
        except Exception as e:
            st.error(f"Training setup failed: {e}")
    if st.session_state.trained:
        st.success(f"{len(st.session_state.trained)} model(s) are ready for auditing.")

elif page == "Run Tests":
    st.title("02 · Automated robustness tests")
    if not st.session_state.trained:
        st.warning("Train at least one model first.")
        st.stop()
    st.write("Each model is evaluated on clean test data and under controlled input perturbations.")
    repetitions = st.slider("Repetitions per perturbation level", 1, 10, 5)
    st.markdown("""
- **Gaussian noise:** adds noise scaled by each feature's standard deviation.
- **Missing values:** randomly masks a percentage of feature values; the model pipeline imputes them.
- **Feature shift:** shifts feature values by a multiple of their training standard deviation.
    """)
    if st.button("Run complete audit", type="primary"):
        Xtr, Xte, ytr, yte = st.session_state.split
        progress = st.progress(0)
        status = st.empty()
        results = {}
        names = list(st.session_state.trained.keys())
        for i, name in enumerate(names):
            status.write(f"Auditing **{name}** …")
            try:
                results[name] = mf.audit_model(
                    name, st.session_state.trained[name], Xtr, ytr, Xte, yte,
                    repetitions=repetitions
                )
            except Exception as e:
                st.error(f"{name}: {e}")
            progress.progress((i + 1) / len(names))
        st.session_state.results = results
        status.success(f"Audit finished for {len(results)} model(s).")
    if st.session_state.results:
        st.success(f"{len(st.session_state.results)} completed audit(s) available. Open Results.")

elif page == "Results":
    st.title("03 · Reliability results")
    results = st.session_state.results
    if not results:
        st.warning("Run the audit first.")
        st.stop()
    summary = []
    for name, r in results.items():
        summary.append({
            "Model": name, "Reliability score*": r["score"],
            **r["performance"], "ECE": r["calibration"].get("ECE", np.nan),
            "Brier score": r["calibration"].get("Brier score", np.nan)
        })
    summary_df = pd.DataFrame(summary).sort_values("Reliability score*", ascending=False)
    st.subheader("Model comparison")
    st.dataframe(summary_df.style.format(precision=3), use_container_width=True)
    st.caption("*Prototype composite score; its weights are configurable design choices, not a certified or universally validated trust measure.")
    chosen = st.selectbox("Inspect model", list(results.keys()))
    r = results[chosen]
    st.divider()
    st.subheader(f"{chosen} · Clean test performance")
    cols = st.columns(4)
    for col, (label, value) in zip(cols, r["performance"].items()):
        col.metric(label, f"{value:.3f}")
    st.subheader("Confidence & calibration")
    if r["calibration"]:
        c1, c2, c3, c4 = st.columns(4)
        for col, key in zip([c1, c2, c3, c4], ["ECE", "Brier score", "Mean confidence", "Over-confidence gap"]):
            val = r["calibration"].get(key, np.nan)
            col.metric(key, "n/a" if not np.isfinite(val) else f"{val:.3f}")
        rel = r["reliability"]
        if not rel.empty:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot([0, 1], [0, 1], "--", label="Perfect calibration")
            ax.plot(rel["Confidence"], rel["Accuracy"], marker="o", label="Model")
            ax.set(xlabel="Mean predicted confidence", ylabel="Observed accuracy", title="Reliability diagram", xlim=(0, 1), ylim=(0, 1))
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
        st.write({
            "Confidence on errors": r["calibration"].get("Confidence on errors"),
            "High-confidence error share": r["calibration"].get("High-confidence error share")
        })
    else:
        st.info("Probability outputs are unavailable for this model; calibration metrics were skipped.")
    st.subheader("Robustness")
    rob = r["robustness"]
    st.dataframe(rob, use_container_width=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    for kind, group in rob.groupby("Test"):
        ax.plot(group["Severity"], group["F1 retention"], marker="o", label=kind)
    ax.axhline(1, linestyle="--", linewidth=1)
    ax.set(xlabel="Perturbation severity", ylabel="F1 retention (clean F1 = 1)", title="Performance retention under stress")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Drift indicators")
    d1, d2, d3 = st.columns(3)
    d1.metric("Features flagged by KS", r["drift_summary"]["Features flagged"])
    psi_val = r["drift_summary"]["Mean PSI"]
    d2.metric("Mean PSI", "n/a" if not np.isfinite(psi_val) else f"{psi_val:.3f}")
    d3.metric("Drift warning", "Yes" if r["drift_summary"]["Drift warning"] else "No")
    st.caption("Drift compares the training feature distributions with the held-out test feature distributions. PSI > 0.25 is used as a heuristic; interpret it with sample size and context.")
    st.dataframe(r["drift_table"], use_container_width=True)
    st.subheader("Error analysis")
    fig, ax = plt.subplots(figsize=(6, 4))
    disp = ConfusionMatrixDisplay(r["confusion_matrix"])
    disp.plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title("Confusion matrix")
    st.pyplot(fig)
    plt.close(fig)
    left, right = st.columns(2)
    with left:
        st.markdown("**Most confused class pairs**")
        st.dataframe(r["confusion_pairs"], use_container_width=True)
    with right:
        st.markdown("**Per-class recall**")
        st.dataframe(r["per_class"], use_container_width=True)

elif page == "Report":
    st.title("04 · Audit report")
    results = st.session_state.results
    if not results:
        st.warning("Run the audit first.")
        st.stop()
    rows = []
    for name, r in results.items():
        rows.append({
            "dataset": st.session_state.get("dataset_info", "Unknown"),
            "model": name,
            "prototype_reliability_score": r["score"],
            **r["performance"],
            **r["calibration"],
            "drift_features_flagged": r["drift_summary"]["Features flagged"],
            "mean_psi": r["drift_summary"]["Mean PSI"],
            "drift_warning": r["drift_summary"]["Drift warning"],
        })
    report = {
        "project": "ModelFit",
        "dataset": st.session_state.get("dataset_info", "Unknown"),
        "target_column": st.session_state.get("target_name", "Unknown"),
        "split": "Stratified 70/30; random_state=42",
        "results": rows,
        "score_note": "Prototype score uses author-defined weights: F1 35%, calibration 20%, robustness 30%, shift stability 15%. It is not a safety certification.",
        "limitations": [
            "Only numeric tabular classification is supported in this prototype.",
            "Drift is estimated by comparing training features with held-out test features.",
            "Synthetic perturbations do not represent every real-world corruption.",
            "Probability calibration metrics are omitted if probability outputs are unavailable.",
            "This tool supports assessment and does not certify a model as universally reliable or safe."
        ]
    }
    st.subheader("Report preview")
    st.json(report)
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
    json_bytes = json.dumps(report, indent=2, default=str).encode("utf-8")
    c1, c2 = st.columns(2)
    c1.download_button("Download results CSV", csv_bytes, "modelfit_results.csv", "text/csv", use_container_width=True)
    c2.download_button("Download audit JSON", json_bytes, "modelfit_audit_report.json", "application/json", use_container_width=True)
    st.info("The report records measured results from this run. Do not substitute illustrative values from the written report for measurements produced by this prototype.")
