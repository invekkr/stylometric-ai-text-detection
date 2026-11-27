# Experiments (`15 Primary + 5 Additional XGBoost = 20 Runs`)

This study evaluates **5 feature configurations (`FC1`–`FC5`)** across **3 primary traditional classifiers (`Logistic Regression`, `Linear SVM`, `Random Forest`)** — producing **15 primary experiments** — plus **5 additional `XGBoost` experiments (`X1`–`X5`)** evaluated on the **exact same dataset, train/test split, feature sets, and preprocessing logic**.

> **Sources of Truth:**
> - **15 Primary Experiments:** [`src/models/run_experiments.py`](../src/models/run_experiments.py) (invoked via [`scripts/run_experiments.py`](../scripts/run_experiments.py))
> - **5 Additional XGBoost Experiments:** [`src/models/run_xgboost_experiments.py`](../src/models/run_xgboost_experiments.py) (invoked via [`scripts/run_xgboost.py`](../scripts/run_xgboost.py))
> - Training scripts are **not** duplicated per folder; each folder documents its corresponding configuration and runs.

## Experimental Matrix

| Experiment Group | Directory | Features (Columns) | LR | Linear SVM | Random Forest | XGBoost *(Additional)* |
|---|---|---:|:---:|:---:|:---:|:---:|
| **FC1** — Lexical & stylometric | [`FC1_lexical_stylometric/`](FC1_lexical_stylometric/README.md) | 14 | Exp. 1 | Exp. 2 | Exp. 3 | X1 |
| **FC2** — Sentence length & punctuation | [`FC2_sentence_punctuation/`](FC2_sentence_punctuation/README.md) | 22 | Exp. 4 | Exp. 5 | Exp. 6 | X3 |
| **FC3** — Readability & POS | [`FC3_readability_pos/`](FC3_readability_pos/README.md) | 27 | Exp. 7 | Exp. 8 | Exp. 9 | X4 |
| **FC4** — TF-IDF | [`FC4_tfidf/`](FC4_tfidf/README.md) | 10,000 | Exp. 10 | Exp. 11 | Exp. 12 | X5 |
| **FC5** — Combined (FC1+FC2+FC3+FC4) | [`FC5_combined/`](FC5_combined/README.md) | 10,063 | Exp. 13 | Exp. 14 | Exp. 15 | X2 |

For complete details on the 5 additional XGBoost runs (`X1`–`X5` in pre-declared run order `FC1, FC5, FC2, FC3, FC4`), see [`experiments/additional_xgboost/README.md`](additional_xgboost/README.md).

## Complete 15-Experiment Specification

- **Training data (all 15):** [`data/processed/features_train.pkl`](../data/processed/features_train.pkl) (12,000 texts: 6,000 human, 6,000 AI across 10 MAGE domains)
- **Testing data (all 15):** [`data/processed/features_test.pkl`](../data/processed/features_test.pkl) (4,000 texts: 2,000 human, 2,000 AI across 10 MAGE domains)
- **Implementation:** [`src/models/run_experiments.py`](../src/models/run_experiments.py) (`make_pipeline`, `make_clf`, `main`)
- **Classifier settings (fixed, `SEED = 42`):**
  - **LR:** `LogisticRegression(max_iter=2000, random_state=42)` with `SimpleImputer(strategy="median")` + `StandardScaler()` on dense features
  - **SVM:** `LinearSVC(dual="auto", max_iter=20000, random_state=42)` with `SimpleImputer(strategy="median")` + `StandardScaler()` on dense features
  - **RF:** `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)` with `SimpleImputer(strategy="median")` only (no scaling)
- **Evaluation metrics:** Accuracy (with 95% bootstrap CI), Precision, Recall, F1 (with 95% bootstrap CI), ROC-AUC, Confusion Matrix (`tn`, `fp`, `fn`, `tp`), Fit time (`fit_seconds`)
- **Saved results (all 15):**
  - Summary metrics: [`results/experiment_metrics/results_15_experiments.csv`](../results/experiment_metrics/results_15_experiments.csv)
  - Per-text test predictions: [`results/predictions/test_predictions.csv`](../results/predictions/test_predictions.csv) (columns `FC{1..5}_{LR,SVM,RF}`)
  - Confusion matrices: [`results/confusion_matrices/confusion_matrices.json`](../results/confusion_matrices/confusion_matrices.json)
  - ROC curve coordinates: [`results/roc_curves/roc_points.json`](../results/roc_curves/roc_points.json)
  - Per-domain test accuracy: [`results/domain_analysis/per_domain_accuracy.csv`](../results/domain_analysis/per_domain_accuracy.csv)
  - Feature weights / importances (LR & RF): [`results/feature_analysis/model_interpretation.json`](../results/feature_analysis/model_interpretation.json)

| Exp. | Config | Classifier | Input Features | Accuracy | F1 | ROC-AUC |
|---:|---|---|---|---:|---:|---:|
| 1 | FC1 | Logistic Regression (`LR`) | 14 dense features | 0.7602 | 0.7347 | 0.8257 |
| 2 | FC1 | Linear SVM (`SVM`) | 14 dense features | 0.7630 | 0.7349 | 0.8267 |
| 3 | FC1 | Random Forest (`RF`) | 14 dense features | 0.7993 | 0.7881 | 0.8860 |
| 4 | FC2 | Logistic Regression (`LR`) | 22 dense features | 0.5975 | 0.5756 | 0.6288 |
| 5 | FC2 | Linear SVM (`SVM`) | 22 dense features | 0.5980 | 0.5768 | 0.6290 |
| 6 | FC2 | Random Forest (`RF`) | 22 dense features | 0.7128 | 0.7019 | 0.7954 |
| 7 | FC3 | Logistic Regression (`LR`) | 27 dense features | 0.5968 | 0.5850 | 0.6216 |
| 8 | FC3 | Linear SVM (`SVM`) | 27 dense features | 0.5950 | 0.5807 | 0.6217 |
| 9 | FC3 | Random Forest (`RF`) | 27 dense features | 0.6920 | 0.6839 | 0.7700 |
| 10 | FC4 | Logistic Regression (`LR`) | 10,000 TF-IDF terms | 0.7040 | 0.6910 | 0.7783 |
| 11 | FC4 | Linear SVM (`SVM`) | 10,000 TF-IDF terms | 0.6833 | 0.6720 | 0.7567 |
| 12 | FC4 | Random Forest (`RF`) | 10,000 TF-IDF terms | 0.7525 | 0.7427 | 0.8261 |
| 13 | FC5 | Logistic Regression (`LR`) | 63 dense + 10,000 TF-IDF | 0.8080 | 0.7952 | 0.8827 |
| 14 | FC5 | Linear SVM (`SVM`) | 63 dense + 10,000 TF-IDF | 0.7863 | 0.7771 | 0.8644 |
| 15 | FC5 | Random Forest (`RF`) | 63 dense + 10,000 TF-IDF | **0.8395** | **0.8285** | **0.9082** |
