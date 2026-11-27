# FC4 — TF-IDF Features (Experiments 10–12)

## Overview

FC4 evaluates a **10,000-term unigram and bigram TF-IDF representation** fitted strictly on the training split inside each scikit-learn `Pipeline`.

- **Implementation file:** [`src/models/run_experiments.py`](../../src/models/run_experiments.py)
- **Training data:** `text` column from [`data/processed/features_train.pkl`](../../data/processed/features_train.pkl) (12,000 texts)
- **Testing data:** `text` column from [`data/processed/features_test.pkl`](../../data/processed/features_test.pkl) (4,000 texts)

## Input Features (10,000)

`TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=10000, sublinear_tf=True)` fitted on training texts only. Stop words are retained because function words carry stylistic signal.

## Experiments in This Group

| Exp. | Key | Classifier | Preprocessing Pipeline | Accuracy (95% CI) | Precision | Recall | F1 | ROC-AUC |
|---:|---|---|---|---|---|---|---|---|
| **10** | `FC4_LR` | Logistic Regression | `TfidfVectorizer` (train only) -> `LogisticRegression(max_iter=2000, random_state=42)` | 0.7040 (0.6898–0.7175) | 0.7227 | 0.6620 | 0.6910 | 0.7783 |
| **11** | `FC4_SVM` | Linear SVM | `TfidfVectorizer` (train only) -> `LinearSVC(dual="auto", max_iter=20000, random_state=42)` | 0.6833 (0.6692–0.6980) | 0.6967 | 0.6490 | 0.6720 | 0.7567 |
| **12** | `FC4_RF` | Random Forest | `TfidfVectorizer` (train only) -> `RandomForestClassifier(n_estimators=200, random_state=42)` | 0.7525 (0.7392–0.7660) | 0.7733 | 0.7145 | 0.7427 | 0.8261 |

## Saved Result Locations

- Rows `exp=10,11,12` in [`results/experiment_metrics/results_15_experiments.csv`](../../results/experiment_metrics/results_15_experiments.csv)
- Columns `FC4_LR`, `FC4_SVM`, `FC4_RF` in [`results/predictions/test_predictions.csv`](../../results/predictions/test_predictions.csv) and [`results/domain_analysis/per_domain_accuracy.csv`](../../results/domain_analysis/per_domain_accuracy.csv)
- Keys `FC4_LR`, `FC4_SVM`, `FC4_RF` in [`results/confusion_matrices/confusion_matrices.json`](../../results/confusion_matrices/confusion_matrices.json) and [`results/roc_curves/roc_points.json`](../../results/roc_curves/roc_points.json)
- `FC4_LR` coefficients and `FC4_RF` feature importances in [`results/feature_analysis/model_interpretation.json`](../../results/feature_analysis/model_interpretation.json)
