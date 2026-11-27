# FC5 — Combined Feature Set: FC1 + FC2 + FC3 + FC4 (Experiments 13–15)

## Overview

FC5 combines all **63 dense interpretable features** (`FC1` + `FC2` + `FC3`) with the **10,000 TF-IDF features** (`FC4`), yielding **10,063 features** via `ColumnTransformer`.

- **Implementation file:** [`src/models/run_experiments.py`](../../src/models/run_experiments.py)
- **Training data:** [`data/processed/features_train.pkl`](../../data/processed/features_train.pkl) (12,000 texts)
- **Testing data:** [`data/processed/features_test.pkl`](../../data/processed/features_test.pkl) (4,000 texts)

## Input Features (10,063)

- **Dense block (63):** `FC1` (14) + `FC2` (22) + `FC3` (27) from [`data/metadata/feature_groups.json`](../../data/metadata/feature_groups.json)
- **Sparse block (10,000):** `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=10000, sublinear_tf=True)` fitted on training texts only

## Experiments in This Group

| Exp. | Key | Classifier | Preprocessing Pipeline | Accuracy (95% CI) | Precision | Recall | F1 | ROC-AUC |
|---:|---|---|---|---|---|---|---|---|
| **13** | `FC5_LR` | Logistic Regression | Dense (`SimpleImputer` + `StandardScaler`) + TF-IDF -> `LogisticRegression` | 0.8080 (0.7965–0.8190) | 0.8520 | 0.7455 | 0.7952 | 0.8827 |
| **14** | `FC5_SVM` | Linear SVM | Dense (`SimpleImputer` + `StandardScaler`) + TF-IDF -> `LinearSVC` | 0.7863 (0.7737–0.7990) | 0.8120 | 0.7450 | 0.7771 | 0.8644 |
| **15** | `FC5_RF` | Random Forest | Dense (`SimpleImputer`) + TF-IDF -> `RandomForestClassifier(n_estimators=200)` | **0.8395** (0.8282–0.8500) | **0.8893** | **0.7755** | **0.8285** | **0.9082** |

> **Best overall result:** Experiment 15 (`FC5_RF`) achieved **83.95% accuracy**, **0.8285 F1**, and **0.9082 ROC-AUC** (with 193 false positives out of 2,000 human test texts, FPR = **9.65%**).

## Saved Result Locations

- Rows `exp=13,14,15` in [`results/experiment_metrics/results_15_experiments.csv`](../../results/experiment_metrics/results_15_experiments.csv)
- Columns `FC5_LR`, `FC5_SVM`, `FC5_RF` in [`results/predictions/test_predictions.csv`](../../results/predictions/test_predictions.csv) and [`results/domain_analysis/per_domain_accuracy.csv`](../../results/domain_analysis/per_domain_accuracy.csv)
- Keys `FC5_LR`, `FC5_SVM`, `FC5_RF` in [`results/confusion_matrices/confusion_matrices.json`](../../results/confusion_matrices/confusion_matrices.json) and [`results/roc_curves/roc_points.json`](../../results/roc_curves/roc_points.json)
- `FC5_LR` coefficients and `FC5_RF` feature importances in [`results/feature_analysis/model_interpretation.json`](../../results/feature_analysis/model_interpretation.json)
