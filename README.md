# Bias Audit & Mitigation of a Hiring/Income Classification Algorithm

An end-to-end fairness audit, bias mitigation, and explainability study on a Logistic Regression classifier trained on the UCI Adult Income dataset (used as a hiring/screening proxy), evaluating gender bias using **AIF360** and **SHAP**.

## Overview
- **Notebook:** `CaseSudy5.ipynb`
- **Dataset:** UCI Adult dataset (`45,222` cleaned records, `82` one-hot encoded features)
- **Protected Attribute:** `sex` (`Male` = privileged, `Female` = unprivileged)
- **Tech Stack:** Python, Scikit-learn, IBM AIF360, SHAP, Pandas, NumPy

## Pipeline & Methodology
1. **Data Cleaning & Encoding:** Dropped missing values and redundant columns (`fnlwgt`, `education`), binary-encoded `sex` and `income_label` (`>50K`), and one-hot encoded categorical features.
2. **Baseline Model ("Fairness Through Unawareness"):** Trained a standardized `LogisticRegression` model excluding `sex` from training features to test whether removing the protected attribute eliminates bias.
3. **Pre-Processing Mitigation (`Reweighing`):** Computed instance weights via `aif360.algorithms.preprocessing.Reweighing` and retrained Logistic Regression.
4. **Post-Processing Mitigation (`EqOddsPostprocessing`):** Calibrated decision thresholds on a validation split to satisfy Equalized Odds across gender groups.
5. **Explainability & Proxy Audit (`SHAP`):** Used `shap.LinearExplainer` for global feature importance, individual rejection explanations, and a matched-pair test exposing proxy discrimination (`marital-status` and `relationship`).

## Key Results
| Stage | Accuracy | Statistical Parity Diff. | Disparate Impact Ratio | Equal Opportunity Diff. |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Unaware)** | `84.33%` | `-0.1748` | `0.3193` | `-0.1019` |
| **Pre-Processing (Reweighing)** | `84.09%` | `-0.0856` | `0.6044` | `0.1395` |
| **Post-Processing (EqOdds)** | `81.73%` | `-0.0890` | `0.6226` | `-0.0309` |

- **Proxy Leakage Finding:** Even with `sex` excluded, identical candidates differing only in gender-correlated proxy features (`Married + Husband` vs. `Never-married + Unmarried`) received approval probabilities of **41.66%** vs. **8.58%**.

## Usage
1. Open `CaseSudy5.ipynb` in Google Colab or Jupyter Notebook.
2. Install dependencies:
   ```bash
   pip install aif360 shap scikit-learn pandas numpy
   ```
3. Run all cells sequentially to reproduce the bias audit, mitigation comparisons, and SHAP explanations.
