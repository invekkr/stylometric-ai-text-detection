# Complete End-to-End Project Workflow

This document maps the exact execution sequence of the project from the raw MAGE dataset to final evaluation tables and figures.

```mermaid
flowchart TD
    A["1. MAGE Dataset (train.csv / test.csv)"] --> B["2. Data Preparation & Cleaning<br/>src/data/prepare_data.py"]
    B --> C["3. Balanced Stratified Sampling<br/>12,000 Train / 4,000 Test"]
    C --> D["4. Per-Document Feature Extraction<br/>src/features/extract_features.py"]
    D --> E["5. Feature Configuration Creation<br/>FC1 (14), FC2 (22), FC3 (27), FC4 (10k), FC5 (10,063)"]
    E --> F["6. 15 Primary Experiments (5 x 3 Pipelines)<br/>src/models/run_experiments.py"]
    E --> F2["6b. 5 Additional XGBoost Experiments (X1-X5)<br/>src/models/run_xgboost_experiments.py"]
    F --> G["7. Test-Set Predictions<br/>results/predictions/test_predictions.csv"]
    F2 --> G2["7b. XGBoost Test Predictions & McNemar<br/>results/predictions/test_predictions_xgboost.csv"]
    G --> H["8. Performance Evaluation & Bootstrap CIs<br/>results/experiment_metrics/results_15_experiments.csv"]
    G2 --> H2["8b. XGBoost Metrics & Sensitivity<br/>results/experiment_metrics/results_xgboost_experiments.csv"]
    G --> I["9. Statistical Comparisons (33 Exact McNemar Tests)<br/>src/evaluation/paired_tests.py"]
    H --> J["10. Visualizations & Final Results<br/>src/evaluation/make_figures.py"]
    I --> J
```

---

## Stage-by-Stage Reference

### Stage 1–2: MAGE Dataset -> Data Preparation & Balanced Sampling
- **Python file:** [`src/data/prepare_data.py`](../src/data/prepare_data.py) (CLI wrapper: [`scripts/run_preprocessing.py`](../scripts/run_preprocessing.py))
- **Input files:**
  - `data/raw/train.csv` *(not included in repo; download from <https://huggingface.co/datasets/yaful/MAGE>)*
  - `data/raw/test.csv` *(not included in repo)*
- **Processing performed:**
  1. Verifies MAGE `label == 1` matches `_human` in `src`; creates `label_ai` (`0 = Human`, `1 = AI`).
  2. Filters to human texts and `_machine_continuation_` texts.
  3. Normalizes whitespace and counts whitespace-separated words (`n_words_raw`).
  4. Drops texts with `< 30` words.
  5. Samples 600 per class per domain (12,000 train) and 200 per class per domain (4,000 test) with `SEED = 42`.
- **Output files:**
  - [`data/sampled/train/sample_train.csv`](../data/sampled/train/sample_train.csv)
  - [`data/sampled/test/sample_test.csv`](../data/sampled/test/sample_test.csv)
  - [`data/metadata/dataset_stats.json`](../data/metadata/dataset_stats.json)
- **Command:**
  ```bash
  python scripts/run_preprocessing.py
  ```
- **Next stage:** Feature Extraction

---

### Stage 3–4: Feature Extraction -> Feature Configuration Definitions
- **Python file:** [`src/features/extract_features.py`](../src/features/extract_features.py) (CLI wrapper: [`scripts/run_feature_extraction.py`](../scripts/run_feature_extraction.py))
- **Input files:**
  - `data/sampled/train/sample_train.csv`
  - `data/sampled/test/sample_test.csv`
- **Processing performed:**
  1. Loads `spaCy` `en_core_web_sm` (`ner` and `lemmatizer` disabled).
  2. Computes 63 per-document features (14 lexical/stylometric, 22 sentence/punctuation, 27 readability/POS/dependency) independently for every text.
  3. Appends features to the sampled DataFrames and saves group membership lists (`FC1`, `FC2`, `FC3`).
- **Output files:**
  - [`data/processed/features_train.pkl`](../data/processed/features_train.pkl)
  - [`data/processed/features_test.pkl`](../data/processed/features_test.pkl)
  - [`data/metadata/feature_groups.json`](../data/metadata/feature_groups.json)
- **Command:**
  ```bash
  python scripts/run_feature_extraction.py
  ```
- **Next stage:** 15 Model Experiments

---

### Stage 5–8: Feature Configuration Creation, 15 Model Experiments, Test Predictions, Performance Evaluation
- **Python file:** [`src/models/run_experiments.py`](../src/models/run_experiments.py) (CLI wrapper: [`scripts/run_experiments.py`](../scripts/run_experiments.py))
- **Input files:**
  - `data/processed/features_train.pkl`
  - `data/processed/features_test.pkl`
  - `data/metadata/feature_groups.json`
- **Processing performed:**
  1. Constructs the 5 configurations (`FC1`, `FC2`, `FC3`, `FC4` TF-IDF, `FC5` combined) × 3 classifiers (`LR`, `SVM`, `RF`).
  2. Fits each scikit-learn `Pipeline` on the 12,000 training rows (median imputation, StandardScaler for LR/SVM, `TfidfVectorizer` on `"text"` for FC4/FC5).
  3. Predicts on the 4,000 test rows and computes accuracy, precision, recall, F1, ROC-AUC, 1,000-resample 95% bootstrap CIs, confusion matrices, ROC curve points, and LR/RF model interpretation weights.
  4. Computes Cohen's *d* feature effect sizes on the training split only.
  5. Computes per-domain test accuracy from saved predictions.
- **Output files:**
  - [`results/experiment_metrics/results_15_experiments.csv`](../results/experiment_metrics/results_15_experiments.csv)
  - [`results/predictions/test_predictions.csv`](../results/predictions/test_predictions.csv)
  - [`results/confusion_matrices/confusion_matrices.json`](../results/confusion_matrices/confusion_matrices.json)
  - [`results/roc_curves/roc_points.json`](../results/roc_curves/roc_points.json)
  - [`results/feature_analysis/model_interpretation.json`](../results/feature_analysis/model_interpretation.json)
  - [`results/feature_analysis/feature_effect_sizes_train.csv`](../results/feature_analysis/feature_effect_sizes_train.csv)
  - [`results/domain_analysis/per_domain_accuracy.csv`](../results/domain_analysis/per_domain_accuracy.csv)
- **Command:**
  ```bash
  python scripts/run_experiments.py
  ```
- **Next stage:** Additional XGBoost Experiments (optional/extension) & Statistical Comparisons

---

### Stage 6b–8b: Additional XGBoost Experiments (`X1`–`X5`)
- **Python file:** [`src/models/run_xgboost_experiments.py`](../src/models/run_xgboost_experiments.py) (CLI wrapper: [`scripts/run_xgboost.py`](../scripts/run_xgboost.py))
- **Input files (read-only):**
  - `data/processed/features_train.pkl`
  - `data/processed/features_test.pkl`
  - `data/metadata/feature_groups.json`
  - `results/predictions/test_predictions.csv` (for paired McNemar comparison against `LR`, `SVM`, `RF`)
- **Processing performed:**
  1. Trains fixed-parameter `XGBClassifier` (`n_estimators=300`, `learning_rate=0.1`, `max_depth=6`, `tree_method="hist"`, `SEED=42`) across all 5 configurations in pre-declared order `['FC1', 'FC5', 'FC2', 'FC3', 'FC4']`.
  2. Computes metrics, 1,000-resample 95% bootstrap CIs, confusion matrices, exact McNemar p-values against `LR`/`SVM`/`RF`, and prefix-overlap sensitivity (`3,882` non-overlapping test rows).
- **Output files:**
  - [`results/experiment_metrics/results_xgboost_experiments.csv`](../results/experiment_metrics/results_xgboost_experiments.csv)
  - [`results/experiment_metrics/xgboost_sensitivity_excluding_prefix_overlap.csv`](../results/experiment_metrics/xgboost_sensitivity_excluding_prefix_overlap.csv)
  - [`results/predictions/test_predictions_xgboost.csv`](../results/predictions/test_predictions_xgboost.csv)
  - [`results/confusion_matrices/confusion_matrices_xgboost.json`](../results/confusion_matrices/confusion_matrices_xgboost.json)
  - [`logs/xgboost_run_log.txt`](../logs/xgboost_run_log.txt)
- **Command:**
  ```bash
  python scripts/run_xgboost.py
  ```
- **Next stage:** Statistical Comparisons & Visualizations

---

### Stage 9: Statistical Comparisons (McNemar Tests)
- **Python file:** [`src/evaluation/paired_tests.py`](../src/evaluation/paired_tests.py) (CLI wrapper: [`scripts/run_evaluation.py`](../scripts/run_evaluation.py))
- **Input file:** `results/predictions/test_predictions.csv`
- **Processing performed:** Runs 33 exact two-sided McNemar binomial tests (`scipy.stats.binomtest`) comparing classifiers within each configuration (15 tests) and feature configurations within each classifier (18 tests).
- **Output file:** [`results/statistical_tests/mcnemar_tests.csv`](../results/statistical_tests/mcnemar_tests.csv)
- **Command:**
  ```bash
  python scripts/run_evaluation.py --tests-only
  ```

---

### Stage 10: Visualizations and Final Results
- **Python file:** [`src/evaluation/make_figures.py`](../src/evaluation/make_figures.py) (CLI wrapper: [`scripts/run_evaluation.py`](../scripts/run_evaluation.py))
- **Input files:**
  - `results/experiment_metrics/results_15_experiments.csv`
  - `data/processed/features_train.pkl`, `data/processed/features_test.pkl`
  - `data/metadata/feature_groups.json`
  - `results/feature_analysis/feature_effect_sizes_train.csv`, `model_interpretation.json`
  - `results/confusion_matrices/confusion_matrices.json`
  - `results/roc_curves/roc_points.json`
  - `results/domain_analysis/per_domain_accuracy.csv`
- **Processing performed:** Draws conceptual methodology diagrams and data-driven result plots directly from saved outputs.
- **Output files:** 21 PNG figures in [`results/figures/`](../results/figures/)
- **Command:**
  ```bash
  python scripts/run_evaluation.py
  ```

---

## Reproducibility Scope Summary

| Stage | Can Run Directly With Included Repo Files? | Prerequisite |
|---|---|---|
| **Stage 1–2 (`run_preprocessing.py`)** | **No** (raw MAGE files excluded for GitHub size limits) | Download `train.csv` & `test.csv` from `yaful/MAGE` into `data/raw/` |
| **Stage 3–4 (`run_feature_extraction.py`)** | **Yes** (uses included `data/sampled/`) | Python packages + `python -m spacy download en_core_web_sm` |
| **Stage 5–8 (`run_experiments.py`)** | **Yes** (uses included `data/processed/`) | Python packages in `requirements.txt` |
| **Stage 6b–8b (`run_xgboost.py`)** | **Yes** (uses included `data/processed/` & `results/predictions/`) | `requirements.txt` (`xgboost`; on macOS also `brew install libomp`) |
| **Stage 9–10 (`run_evaluation.py`)** | **Yes** (uses included `results/` & `data/processed/`) | Python packages in `requirements.txt` |
