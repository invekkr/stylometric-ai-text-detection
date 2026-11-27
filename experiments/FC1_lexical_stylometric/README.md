# FC1 — Lexical and Stylometric Features (Experiments 1–3)

## Overview

FC1 evaluates **14 interpretable lexical richness and surface stylometric features** extracted per document without relying on topic-specific vocabulary.

- **Implementation file:** [`src/models/run_experiments.py`](../../src/models/run_experiments.py) (feature extraction in [`src/features/extract_features.py`](../../src/features/extract_features.py))
- **Training data:** [`data/processed/features_train.pkl`](../../data/processed/features_train.pkl) (12,000 texts; `label_ai` in `{0, 1}`)
- **Testing data:** [`data/processed/features_test.pkl`](../../data/processed/features_test.pkl) (4,000 texts)
- **Feature list definition:** `FC1` in [`data/metadata/feature_groups.json`](../../data/metadata/feature_groups.json)

## Input Features (14)

`ttr`, `root_ttr_guiraud`, `log_ttr_herdan`, `mattr_50`, `yule_k`, `hapax_ratio`, `dis_legomena_ratio`, `hapax_type_ratio`, `word_entropy`, `stopword_ratio`, `long_word_ratio`, `capitalised_word_ratio`, `digit_char_ratio`, `uppercase_char_ratio`

## Experiments in This Group

| Exp. | Key | Classifier | Preprocessing Pipeline | Accuracy (95% CI) | Precision | Recall | F1 | ROC-AUC |
|---:|---|---|---|---|---|---|---|---|
| **1** | `FC1_LR` | Logistic Regression | `SimpleImputer(median)` -> `StandardScaler` -> `LogisticRegression(max_iter=2000, random_state=42)` | 0.7602 (0.7470–0.7733) | 0.8223 | 0.6640 | 0.7347 | 0.8257 |
| **2** | `FC1_SVM` | Linear SVM | `SimpleImputer(median)` -> `StandardScaler` -> `LinearSVC(dual="auto", max_iter=20000, random_state=42)` | 0.7630 (0.7497–0.7760) | 0.8338 | 0.6570 | 0.7349 | 0.8267 |
| **3** | `FC1_RF` | Random Forest | `SimpleImputer(median)` -> `RandomForestClassifier(n_estimators=200, random_state=42)` | 0.7993 (0.7875–0.8112) | 0.8345 | 0.7465 | 0.7881 | 0.8860 |

## Saved Result Locations

- Rows `exp=1,2,3` in [`results/experiment_metrics/results_15_experiments.csv`](../../results/experiment_metrics/results_15_experiments.csv)
- Columns `FC1_LR`, `FC1_SVM`, `FC1_RF` in [`results/predictions/test_predictions.csv`](../../results/predictions/test_predictions.csv) and [`results/domain_analysis/per_domain_accuracy.csv`](../../results/domain_analysis/per_domain_accuracy.csv)
- Keys `FC1_LR`, `FC1_SVM`, `FC1_RF` in [`results/confusion_matrices/confusion_matrices.json`](../../results/confusion_matrices/confusion_matrices.json) and [`results/roc_curves/roc_points.json`](../../results/roc_curves/roc_points.json)
- `FC1_LR` coefficients and `FC1_RF` feature importances in [`results/feature_analysis/model_interpretation.json`](../../results/feature_analysis/model_interpretation.json)
