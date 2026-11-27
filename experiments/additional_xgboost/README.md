# Additional Experiments: XGBoost Across `FC1`–`FC5` (`X1`–`X5`)

> **Distinction from Core Study:** The core minor project evaluates 3 primary classifiers (`LR`, `Linear SVM`, `Random Forest`) across `FC1`–`FC5` (**15 primary experiments**). This directory documents the **5 additional XGBoost experiments (`X1`–`X5`)** evaluated on the **exact same dataset, train/test split, feature definitions, and preprocessing pipeline**, bringing the complete experimental suite to **20 classifier runs** (`15 primary + 5 additional XGBoost`).

---

## Experimental Setup

- **Implementation:** [`src/models/run_xgboost_experiments.py`](../../src/models/run_xgboost_experiments.py) (CLI: [`scripts/run_xgboost.py`](../../scripts/run_xgboost.py))
- **Training data:** [`data/processed/features_train.pkl`](../../data/processed/features_train.pkl) (12,000 texts; 6,000 Human / 6,000 AI across 10 MAGE domains)
- **Testing data:** [`data/processed/features_test.pkl`](../../data/processed/features_test.pkl) (4,000 texts; 2,000 Human / 2,000 AI across 10 MAGE domains)
- **Feature-group definitions:** [`data/metadata/feature_groups.json`](../../data/metadata/feature_groups.json) (`FC1=14`, `FC2=22`, `FC3=27`, `FC4=10,000 TF-IDF`, `FC5=10,063`)
- **Pre-declared run order:** `['FC1', 'FC5', 'FC2', 'FC3', 'FC4']` (`X1` through `X5`)
- **Preprocessing pipeline:** Identical to the primary 15 experiments for tree models:
  - `SimpleImputer(strategy="median")` fitted on training data only (no `StandardScaler`, as XGBoost is tree-based).
  - `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=10000, sublinear_tf=True)` fitted on training texts only (`FC4`, `FC5`).
- **Fixed Hyperparameters (`xgboost 3.4.1`, no tuning, no early stopping):**
  - `n_estimators=300`, `learning_rate=0.1`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=1`, `reg_lambda=1.0`, `tree_method="hist"`, `objective="binary:logistic"`, `eval_metric="logloss"`, `random_state=42`, `n_jobs=-1`

---

## Actual Results (`X1`–`X5`)

| Run Order ID | Config | Features | Accuracy (95% CI) | Precision | Recall | F1 (95% CI) | ROC-AUC | FPR | Fit Time (s) |
|---:|---|---:|---|---:|---:|---|---:|---:|---:|
| **X1** | `FC1` (Lexical & stylometric) | 14 | 0.7960 (0.7832–0.8073) | 0.8264 | 0.7495 | 0.7861 (0.7712–0.8003) | 0.8827 | 15.75% | 0.671 |
| **X2** | `FC5` (Combined) | 10,063 | **0.8578** (0.8477–0.8690) | **0.8925** | **0.8135** | **0.8512** (0.8396–0.8629) | **0.9352** | **9.80%** | 19.007 |
| **X3** | `FC2` (Sentence & punct.) | 22 | 0.7265 (0.7125–0.7410) | 0.7407 | 0.6970 | 0.7182 (0.7014–0.7347) | 0.8075 | 24.40% | 0.701 |
| **X4** | `FC3` (Readability & POS) | 27 | 0.7047 (0.6895–0.7180) | 0.7127 | 0.6860 | 0.6991 (0.6832–0.7142) | 0.7838 | 27.65% | 0.713 |
| **X5** | `FC4` (TF-IDF) | 10,000 | 0.7658 (0.7535–0.7788) | 0.7764 | 0.7465 | 0.7612 (0.7470–0.7752) | 0.8510 | 21.50% | 19.659 |

---

## Comparison Against the 15 Primary Experiments (Exact McNemar Tests)

| Config | XGBoost Acc | RF Acc | Δ Acc (XGB − RF) | McNemar *p* vs. RF | McNemar *p* vs. LR | McNemar *p* vs. SVM |
|---|---:|---:|---:|---:|---:|---:|
| **FC1** | 0.7960 | **0.7993** | `-0.32` pts | `0.4848` | `< 0.001` | `< 0.001` |
| **FC2** | **0.7265** | 0.7128 | `+1.38` pts | `0.0250` | `< 0.001` | `< 0.001` |
| **FC3** | **0.7047** | 0.6920 | `+1.28` pts | `0.0403` | `< 0.001` | `< 0.001` |
| **FC4** | **0.7658** | 0.7525 | `+1.33` pts | `0.0418` | `< 0.001` | `< 0.001` |
| **FC5** | **0.8578** | 0.8395 | **`+1.82` pts** | **`< 0.001` (`9.12e-5`)** | `< 0.001` | `< 0.001` |

- **Prefix-overlap sensitivity (`3,882` rows excluding 118 shared-prefix test rows):** `FC5 + XGBoost` accuracy shifts from `85.78%` to `85.60%` (`-0.17` pts), showing < 0.4 pt impact across all five configurations.

---

## Saved Result Locations

- **Metrics & McNemar p-values:** [`results/experiment_metrics/results_xgboost_experiments.csv`](../../results/experiment_metrics/results_xgboost_experiments.csv)
- **Prefix-overlap sensitivity:** [`results/experiment_metrics/xgboost_sensitivity_excluding_prefix_overlap.csv`](../../results/experiment_metrics/xgboost_sensitivity_excluding_prefix_overlap.csv)
- **Predictions & probability scores:** [`results/predictions/test_predictions_xgboost.csv`](../../results/predictions/test_predictions_xgboost.csv) (`pred__FC*_XGB`, `score__FC*_XGB`)
- **Confusion matrices:** [`results/confusion_matrices/confusion_matrices_xgboost.json`](../../results/confusion_matrices/confusion_matrices_xgboost.json)
- **Comparison figure:** [`results/figures/fig_xgboost_classifier_comparison.png`](../../results/figures/fig_xgboost_classifier_comparison.png)
- **Execution log:** [`logs/xgboost_run_log.txt`](../../logs/xgboost_run_log.txt)
- **Formatted comparison tables:** [`reports/supplementary/tables/Table_B_xgboost_vs_original_classifiers.md`](../../reports/supplementary/tables/Table_B_xgboost_vs_original_classifiers.md) and [`Table_B2_xgboost_minus_random_forest.md`](../../reports/supplementary/tables/Table_B2_xgboost_minus_random_forest.md)
