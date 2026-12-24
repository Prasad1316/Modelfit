# ModelFit

**ModelFit** is a local Streamlit application for evaluating tabular classification models beyond raw accuracy. It brings predictive performance, probability calibration, robustness under controlled perturbations, distribution drift indicators, and error analysis into one repeatable workflow.

## Features

- **Datasets:** Includes built-in datasets (Breast Cancer, Wine, Digits) and supports custom numeric CSV uploads (last column as target).
- **Models:** Evaluates Logistic Regression, Gaussian Naive Bayes, KNN (k=5), SVM (RBF), and Random Forest using a standardized `SimpleImputer → StandardScaler → Classifier` pipeline.
- **Calibration:** Computes ECE (Expected Calibration Error), Brier score, mean confidence, over-confidence gap, and reliability diagrams.
- **Robustness Sweeps:** Stress-tests models across repeated seeded runs of Gaussian noise, missing values, and feature shifts.
- **Drift Detection:** Compares training and test feature distributions using the two-sample KS test (Bonferroni-corrected) and Population Stability Index (PSI).
- **Error Analysis & Export:** Visualizes confusion matrices, top confused pairs, per-class recall, and exports audit reports as CSV and JSON.

## Project Structure

```text
ModelFit/
├── app.py              # Streamlit UI
├── modelfit.py         # Core evaluation, robustness, calibration, and drift engine
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

## Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/Prasad1316/ModelFit.git
   cd ModelFit
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the app**
   ```bash
   streamlit run app.py
   ```

## Composite Score Note

The prototype reliability score uses author-defined weights (`F1: 35%`, `Calibration: 20%`, `Robustness: 30%`, `Shift stability: 15%`). It is intended as an evaluation aid, not a safety certification.

## Limitations

- Only numeric tabular classification is currently supported.
- Drift is estimated by comparing training and held-out test splits.
- Synthetic perturbations do not cover every real-world data corruption.
