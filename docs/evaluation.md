# Evaluation Protocol & Statistical Analysis

## 1. Classification Metrics
With `AI = 1` as the positive class and `Human = 0` as the negative class, [`src/models/run_experiments.py`](../src/models/run_experiments.py) computes on the 4,000-text test split:
- **Accuracy:** `(TP + TN) / (TP + TN + FP + FN)` (appropriate because test classes are exactly balanced: 2,000 Human / 2,000 AI).
- **Precision:** `TP / (TP + FP)`
- **Recall:** `TP / (TP + FN)`
- **F1-score:** Harmonic mean of precision and recall
- **ROC-AUC:** Computed from `predict_proba[:, 1]` for Logistic Regression and Random Forest, and `decision_function` for Linear SVM
- **Confusion matrix:** Saved for all 15 models in [`results/confusion_matrices/confusion_matrices.json`](../results/confusion_matrices/confusion_matrices.json)

## 2. Bootstrap Confidence Intervals
- Computed via `bootstrap_ci()` in [`src/models/run_experiments.py`](../src/models/run_experiments.py) using **1,000 percentile bootstrap resamples** (`SEED = 42`) of the 4,000 test predictions.
- Covers **test-set sampling uncertainty only** (not training-set resampling or multi-seed classifier variance).
- Saved in `acc_ci_low`, `acc_ci_high`, `f1_ci_low`, `f1_ci_high` in [`results/experiment_metrics/results_15_experiments.csv`](../results/experiment_metrics/results_15_experiments.csv).

## 3. Exact McNemar Paired Tests
Computed post-hoc on saved predictions (`results/predictions/test_predictions.csv`) without refitting by [`src/evaluation/paired_tests.py`](../src/evaluation/paired_tests.py), producing **33 tests** in [`results/statistical_tests/mcnemar_tests.csv`](../results/statistical_tests/mcnemar_tests.csv):
- **15 classifier comparisons** (LR vs. SVM, LR vs. RF, SVM vs. RF within each of FC1–FC5)
- **18 configuration comparisons** (FC5 vs. FC1, FC5 vs. FC4, FC1 vs. FC4, FC1 vs. FC2, FC1 vs. FC3, FC2 vs. FC3 within each classifier)

Key findings (Bonferroni threshold for 33 tests at `alpha = 0.05` is `~0.0015`):
- **RF vs. LR and RF vs. SVM:** `p < 0.001` across all 5 configurations.
- **LR vs. SVM:** No significant difference on FC1 (`p = 0.215`), FC2 (`p = 0.864`), or FC3 (`p = 0.457`); LR outperforms SVM on FC4 (`p = 0.00025`) and FC5 (`p = 0.00005`).
- **FC5 vs. FC1:** Significant for all 3 classifiers (`LR p < 0.001`, `SVM p = 0.00133`, `RF p < 0.001`).
- **FC1 vs. FC4:** Significant for all 3 classifiers (`p < 0.001` for LR, SVM, RF).

### Additional XGBoost McNemar Comparisons (`results_xgboost_experiments.csv`)
[`src/models/run_xgboost_experiments.py`](../src/models/run_xgboost_experiments.py) also computes exact McNemar tests comparing XGBoost against `LR`, `SVM`, and `RF` on the identical 4,000 test texts:
- **XGBoost vs. LR and SVM:** `p < 0.001` across all 5 configurations (`FC1`–`FC5`).
- **XGBoost vs. RF on FC5:** `+1.82` percentage points (`85.78%` vs `83.95%`, `p = 9.12e-5 < 0.001`).
- **XGBoost vs. RF on FC1–FC4:** No statistically robust difference on `FC1` (`p = 0.485`), and marginal differences on `FC2` (`p = 0.025`), `FC3` (`p = 0.040`), and `FC4` (`p = 0.042`).

## 4. Per-Domain Breakdown & Interpretability
- **Per-domain accuracy** ([`results/domain_analysis/per_domain_accuracy.csv`](../results/domain_analysis/per_domain_accuracy.csv)): Evaluates each already-fitted model separately on each of the 10 MAGE domains (400 test texts/domain). This is an in-domain breakdown, **not** cross-domain testing.
- **Training-split Cohen's *d*** ([`results/feature_analysis/feature_effect_sizes_train.csv`](../results/feature_analysis/feature_effect_sizes_train.csv)): Maximum `|d| = 0.21` (`hapax_ratio`), showing individual features carry weak signal alone.

## 5. Honest Limitations
- **No 5% FPR threshold calibration:** Unlike RAID, this project does not calibrate thresholds on a validation split for a fixed 5% FPR; all predictions use default thresholds (`FC5_RF` FPR = **9.65%**, i.e., 193/2,000 human texts flagged).
- **Prompt-prefix overlap:** 118/4,000 test texts share a 30-word prefix with training texts (`audit/audit_D.txt`).
