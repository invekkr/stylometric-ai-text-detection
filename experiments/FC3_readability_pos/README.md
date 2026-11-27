# FC3 — Readability and Part-of-Speech Features (Experiments 7–9)

## Overview

FC3 evaluates **27 readability indices, Universal POS proportions, lexical density, and mean dependency distance** extracted per document with `spaCy` and `textstat`.

- **Implementation file:** [`src/models/run_experiments.py`](../../src/models/run_experiments.py) (feature extraction in [`src/features/extract_features.py`](../../src/features/extract_features.py))
- **Training data:** [`data/processed/features_train.pkl`](../../data/processed/features_train.pkl) (12,000 texts)
- **Testing data:** [`data/processed/features_test.pkl`](../../data/processed/features_test.pkl) (4,000 texts)
- **Feature list definition:** `FC3` in [`data/metadata/feature_groups.json`](../../data/metadata/feature_groups.json)

## Input Features (27)

- **Readability & syllables (8):** `flesch_reading_ease`, `flesch_kincaid_grade`, `gunning_fog`, `smog_index`, `automated_readability_index`, `coleman_liau_index`, `dale_chall`, `syllables_per_word`
- **Universal POS proportions (17):** `pos_adj`, `pos_adp`, `pos_adv`, `pos_aux`, `pos_cconj`, `pos_det`, `pos_intj`, `pos_noun`, `pos_num`, `pos_part`, `pos_pron`, `pos_propn`, `pos_punct`, `pos_sconj`, `pos_sym`, `pos_verb`, `pos_x`
- **Syntactic / content density (2):** `lexical_density`, `mean_dependency_distance`

> **Note:** `pos_punct` overlaps conceptually with FC2 punctuation frequencies, and `lexical_density` is computed from content-word POS proportions inside FC3.

## Experiments in This Group

| Exp. | Key | Classifier | Preprocessing Pipeline | Accuracy (95% CI) | Precision | Recall | F1 | ROC-AUC |
|---:|---|---|---|---|---|---|---|---|
| **7** | `FC3_LR` | Logistic Regression | `SimpleImputer(median)` -> `StandardScaler` -> `LogisticRegression(max_iter=2000, random_state=42)` | 0.5968 (0.5825–0.6120) | 0.6025 | 0.5685 | 0.5850 | 0.6216 |
| **8** | `FC3_SVM` | Linear SVM | `SimpleImputer(median)` -> `StandardScaler` -> `LinearSVC(dual="auto", max_iter=20000, random_state=42)` | 0.5950 (0.5807–0.6105) | 0.6019 | 0.5610 | 0.5807 | 0.6217 |
| **9** | `FC3_RF` | Random Forest | `SimpleImputer(median)` -> `RandomForestClassifier(n_estimators=200, random_state=42)` | 0.6920 (0.6775–0.7063) | 0.7023 | 0.6665 | 0.6839 | 0.7700 |

## Saved Result Locations

- Rows `exp=7,8,9` in [`results/experiment_metrics/results_15_experiments.csv`](../../results/experiment_metrics/results_15_experiments.csv)
- Columns `FC3_LR`, `FC3_SVM`, `FC3_RF` in [`results/predictions/test_predictions.csv`](../../results/predictions/test_predictions.csv) and [`results/domain_analysis/per_domain_accuracy.csv`](../../results/domain_analysis/per_domain_accuracy.csv)
- Keys `FC3_LR`, `FC3_SVM`, `FC3_RF` in [`results/confusion_matrices/confusion_matrices.json`](../../results/confusion_matrices/confusion_matrices.json) and [`results/roc_curves/roc_points.json`](../../results/roc_curves/roc_points.json)
- `FC3_LR` coefficients and `FC3_RF` feature importances in [`results/feature_analysis/model_interpretation.json`](../../results/feature_analysis/model_interpretation.json)
