# FC2 — Sentence-Length and Punctuation Features (Experiments 4–6)

## Overview

FC2 evaluates **22 interpretable sentence-rhythm, word-length, and punctuation features** extracted per document.

- **Implementation file:** [`src/models/run_experiments.py`](../../src/models/run_experiments.py) (feature extraction in [`src/features/extract_features.py`](../../src/features/extract_features.py))
- **Training data:** [`data/processed/features_train.pkl`](../../data/processed/features_train.pkl) (12,000 texts)
- **Testing data:** [`data/processed/features_test.pkl`](../../data/processed/features_test.pkl) (4,000 texts)
- **Feature list definition:** `FC2` in [`data/metadata/feature_groups.json`](../../data/metadata/feature_groups.json)

## Input Features (22)

`avg_sentence_len`, `std_sentence_len`, `cv_sentence_len`, `median_sentence_len`, `max_sentence_len`, `long_sentence_ratio`, `short_sentence_ratio`, `avg_word_len`, `std_word_len`, `punct_comma_per_word`, `punct_period_per_word`, `punct_semicolon_per_word`, `punct_colon_per_word`, `punct_exclamation_per_word`, `punct_question_per_word`, `punct_hyphen_per_word`, `punct_apostrophe_per_word`, `punct_double_quote_per_word`, `punct_open_paren_per_word`, `punct_close_paren_per_word`, `punct_total_per_word`, `commas_per_sentence`

## Experiments in This Group

| Exp. | Key | Classifier | Preprocessing Pipeline | Accuracy (95% CI) | Precision | Recall | F1 | ROC-AUC |
|---:|---|---|---|---|---|---|---|---|
| **4** | `FC2_LR` | Logistic Regression | `SimpleImputer(median)` -> `StandardScaler` -> `LogisticRegression(max_iter=2000, random_state=42)` | 0.5975 (0.5830–0.6122) | 0.6087 | 0.5460 | 0.5756 | 0.6288 |
| **5** | `FC2_SVM` | Linear SVM | `SimpleImputer(median)` -> `StandardScaler` -> `LinearSVC(dual="auto", max_iter=20000, random_state=42)` | 0.5980 (0.5833–0.6125) | 0.6089 | 0.5480 | 0.5768 | 0.6290 |
| **6** | `FC2_RF` | Random Forest | `SimpleImputer(median)` -> `RandomForestClassifier(n_estimators=200, random_state=42)` | 0.7128 (0.6998–0.7268) | 0.7294 | 0.6765 | 0.7019 | 0.7954 |

## Saved Result Locations

- Rows `exp=4,5,6` in [`results/experiment_metrics/results_15_experiments.csv`](../../results/experiment_metrics/results_15_experiments.csv)
- Columns `FC2_LR`, `FC2_SVM`, `FC2_RF` in [`results/predictions/test_predictions.csv`](../../results/predictions/test_predictions.csv) and [`results/domain_analysis/per_domain_accuracy.csv`](../../results/domain_analysis/per_domain_accuracy.csv)
- Keys `FC2_LR`, `FC2_SVM`, `FC2_RF` in [`results/confusion_matrices/confusion_matrices.json`](../../results/confusion_matrices/confusion_matrices.json) and [`results/roc_curves/roc_points.json`](../../results/roc_curves/roc_points.json)
- `FC2_LR` coefficients and `FC2_RF` feature importances in [`results/feature_analysis/model_interpretation.json`](../../results/feature_analysis/model_interpretation.json)
