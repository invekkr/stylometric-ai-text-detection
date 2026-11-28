# A Comparative Study of Stylometric and Linguistic Feature Configurations for AI-Generated Text Detection Using Traditional Machine Learning

A controlled experimental comparison of **five interpretable and lexical feature configurations (`FC1`–`FC5`)** across **three primary traditional machine-learning classifiers (Logistic Regression, Linear SVM, and Random Forest — 15 primary experiments)**, extended with **five additional `XGBoost` experiments (`X1`–`X5`)** evaluated on the identical balanced **MAGE** split (`12,000` training texts, `4,000` test texts across 10 domains and 27 generators).

---

## 1. Project Overview

Large Language Models (LLMs) can generate fluent English prose across essays, news summaries, question answering, scientific text, and stories. Distinguishing **human-written** text from **AI-generated** text is important for academic integrity, publishing authentication, and misinformation mitigation.

Many modern detectors rely on large neural networks or fine-tuned transformers whose decisions are difficult to inspect. This 3rd-semester minor project studies the transparent end of the spectrum: **interpretable stylometric, structural, grammatical, and lexical features** paired with **traditional machine-learning classifiers** trained on a standard CPU.

---

## 2. Research Objective

The goal is **not** to propose a new deep-learning architecture, but to conduct a **controlled, reproducible comparative evaluation** answering:
1. How effectively do different linguistic and stylometric feature groups separate human and AI text?
2. Which single feature configuration performs best on its own?
3. Does combining all feature groups improve detection over the best single group?
4. How do linear classifiers (Logistic Regression, Linear SVM) compare with a non-linear tree ensemble (Random Forest) under identical experimental conditions?

---

## 3. Research Methodology

Each experiment is implemented as a single `scikit-learn` `Pipeline` (`ColumnTransformer` -> classifier) in [`src/models/run_experiments.py`](src/models/run_experiments.py):
- **Imputation:** `SimpleImputer(strategy="median")` fitted on training data only.
- **Scaling:** `StandardScaler()` fitted on training data only for **Logistic Regression** and **Linear SVM**; omitted for **Random Forest** (tree splits are scale-invariant).
- **TF-IDF Vectorization:** `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=10000, sublinear_tf=True)` fitted on training texts only.
- **Fixed Hyperparameters:** Chosen in advance (`SEED = 42`); no hyperparameter tuning or threshold selection on test data.

```mermaid
flowchart LR
    A["MAGE Raw CSVs<br/>(train.csv / test.csv)"] --> B["Balanced Sampling<br/>12k Train / 4k Test<br/>(>= 30 words, continuation)"]
    B --> C["Feature Extraction<br/>63 Dense Features<br/>(FC1 + FC2 + FC3)"]
    C --> D["Pipeline Fit (Train Only)<br/>Imputer + Scaler / TF-IDF"]
    D --> E["15 Experiments<br/>5 Configs x 3 Classifiers"]
    E --> F["Evaluation<br/>Metrics, 95% Bootstrap CIs,<br/>33 McNemar Tests, Figures"]
```

For full details, see [`docs/methodology.md`](docs/methodology.md) and [`docs/workflow.md`](docs/workflow.md).

---

## 4. Feature Configurations

| Configuration | Description | Features | Extractor / Source |
|---|---|---:|---|
| **FC1** | Lexical & stylometric (TTR, Guiraud, Herdan, MATTR-50, Yule's K, hapax/dis-legomena ratios, word entropy, stopword/long-word/case/digit ratios) | 14 | [`extract_features.py`](src/features/extract_features.py) |
| **FC2** | Sentence length & punctuation (sentence-length mean/std/CV/median/max, long/short sentence ratios, word-length mean/std, 11 punctuation counts/word, total punct/word, commas/sentence) | 22 | [`extract_features.py`](src/features/extract_features.py) |
| **FC3** | Readability & POS (7 readability scores, syllables/word, 17 Universal POS proportions, lexical density, mean dependency distance) | 27 | [`extract_features.py`](src/features/extract_features.py) |
| **FC4** | TF-IDF (unigrams & bigrams, lowercased, `min_df=5`, top 10,000 terms, sublinear TF) | 10,000 | `TfidfVectorizer` (train split only) |
| **FC5** | Combined (`FC1` + `FC2` + `FC3` + `FC4`) | 10,063 | `ColumnTransformer` |

Full feature definitions are documented in [`docs/feature_configurations.md`](docs/feature_configurations.md) and [`data/metadata/feature_groups.json`](data/metadata/feature_groups.json).

---

## 5. Machine Learning Models

Only traditional / tabular machine-learning classifiers are used (no CNNs, RNNs, BERT, RoBERTa, or LLM classifiers):

### Primary Classifiers (15 Core Experiments — [`src/models/run_experiments.py`](src/models/run_experiments.py))
1. **Logistic Regression (`LR`):** `LogisticRegression(max_iter=2000, random_state=42)` — linear probabilistic model (`C = 1.0`, L2 penalty).
2. **Linear Support Vector Machine (`SVM`):** `LinearSVC(dual="auto", max_iter=20000, random_state=42)` — maximum-margin linear classifier (`C = 1.0`, squared hinge loss).
3. **Random Forest (`RF`):** `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)` — non-linear ensemble of 200 decision trees using Gini impurity.

### Additional Classifier (5 Additional Experiments — [`src/models/run_xgboost_experiments.py`](src/models/run_xgboost_experiments.py))
4. **XGBoost (`XGBoost`):** `XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0, tree_method="hist", objective="binary:logistic", eval_metric="logloss", random_state=42, n_jobs=-1)` — gradient-boosted decision tree ensemble trained on the exact same `features_train.pkl` / `features_test.pkl` split with no scaling and no tuning.

---

## 6. Experimental Design

Crossing the **5 feature configurations** with the **3 primary classifiers** produces **15 primary experiments** (`Exp. 1–15`), and evaluating **XGBoost** across the same 5 configurations produces **5 additional experiments** (`X1–X5`, run in pre-declared order `FC1, FC5, FC2, FC3, FC4`):

| Config \ Classifier | Logistic Regression | Linear SVM | Random Forest | XGBoost *(Additional)* | Documentation |
|---|:---:|:---:|:---:|:---:|---|
| **FC1** (14 features) | Exp. 1 | Exp. 2 | Exp. 3 | X1 | [`experiments/FC1_lexical_stylometric/`](experiments/FC1_lexical_stylometric/README.md) |
| **FC2** (22 features) | Exp. 4 | Exp. 5 | Exp. 6 | X3 | [`experiments/FC2_sentence_punctuation/`](experiments/FC2_sentence_punctuation/README.md) |
| **FC3** (27 features) | Exp. 7 | Exp. 8 | Exp. 9 | X4 | [`experiments/FC3_readability_pos/`](experiments/FC3_readability_pos/README.md) |
| **FC4** (10,000 TF-IDF) | Exp. 10 | Exp. 11 | Exp. 12 | X5 | [`experiments/FC4_tfidf/`](experiments/FC4_tfidf/README.md) |
| **FC5** (10,063 combined) | Exp. 13 | Exp. 14 | Exp. 15 | X2 | [`experiments/FC5_combined/`](experiments/FC5_combined/README.md) |

See [`experiments/README.md`](experiments/README.md) and [`experiments/additional_xgboost/README.md`](experiments/additional_xgboost/README.md) for full details.

---

## 7. Dataset Information

- **Source:** **MAGE** (*Machine-Generated Text Detection in the Wild*, <https://huggingface.co/datasets/yaful/MAGE>).
- **Domains (10):** `cmv`, `eli5`, `hswag`, `roct`, `sci_gen`, `squad`, `tldr`, `wp`, `xsum`, `yelp`.
- **Filtering & Preprocessing ([`src/data/prepare_data.py`](src/data/prepare_data.py)):**
  - Keeps human texts and `continuation`-prompt AI texts (`27` generators).
  - Re-derives labels from `src` so **`0 = Human-written`** and **`1 = AI-generated`** (MAGE's raw `label` uses the reverse: `1 = Human`, `0 = Machine`).
  - Normalizes whitespace without stripping case, punctuation, or stop words; drops texts `< 30` words.
- **Balanced Samples Included in Repository:**
  - **Training ([`data/sampled/train/sample_train.csv`](data/sampled/train/sample_train.csv)):** `12,000` texts (`600` per class per domain; `6,000` human / `6,000` AI).
  - **Testing ([`data/sampled/test/sample_test.csv`](data/sampled/test/sample_test.csv)):** `4,000` texts (`200` per class per domain; `2,000` human / `2,000` AI).
- **Pre-extracted Features:** Stored in [`data/processed/features_train.pkl`](data/processed/features_train.pkl) and [`data/processed/features_test.pkl`](data/processed/features_test.pkl).
- **Raw CSV Exclusion:** Raw MAGE CSVs (~548 MB total; `train.csv` is ~404 MB) are excluded for GitHub's 100 MB file-size limit; see [`data/raw/README.md`](data/raw/README.md).

---

## 8. Repository Structure

| Directory | Purpose |
|---|---|
| [`data/`](data/README.md) | Sampled CSVs, extracted feature pickles, metadata JSONs, and raw-download instructions |
| [`src/`](src/README.md) | Modular source package (`config.py`, `data/`, `features/`, `models/`, `evaluation/`, `utils/`) |
| [`scripts/`](scripts/) | Beginner-friendly CLI entry points for each pipeline stage |
| [`experiments/`](experiments/README.md) | Structured documentation of all 15 experiments (`FC1`–`FC5`) |
| [`results/`](results/README.md) | Preserved metrics, predictions, confusion matrices, ROC points, McNemar tests, and 21 figures |
| [`logs/`](logs/run_log.txt) | Console execution log from the 15-experiment run |
| [`audit/`](audit/README.md) | Verification audit evidence, duplicate/prefix checks, and documented limitations |
| [`docs/`](docs/workflow.md) | Detailed methodology, workflow, feature definitions, and PDF literature references |
| [`reports/`](reports/README.md) | Final 7-chapter report (`final_report.pdf`/`.docx`), builder scripts, and supplementary extension study |

See [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md) for the complete tree and file-relocation list.

---

## 9. Technologies Used

- **Language:** Python (tested on Python 3.12.11)
- **Data & Numerics:** `pandas`, `numpy`
- **NLP & Feature Extraction:** `spaCy` (`en_core_web_sm`), `textstat`
- **Machine Learning & Pipelines:** `scikit-learn` (`LogisticRegression`, `LinearSVC`, `RandomForestClassifier`, `TfidfVectorizer`, `SimpleImputer`, `StandardScaler`, `ColumnTransformer`, `Pipeline`), `xgboost` (`XGBClassifier`)
- **Statistics & Plotting:** `scipy` (`binomtest`), `matplotlib`

---

## 10. Installation

```bash
# 1. Create and activate a virtual environment (Python 3.10–3.12 recommended)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install required dependencies (includes xgboost)
pip install -r requirements.txt
# On macOS, XGBoost also requires OpenMP runtime:
# brew install libomp

# 3. Download the spaCy English pipeline (needed only if re-running feature extraction)
python -m spacy download en_core_web_sm
```

---

## 11. Execution Guide

Because sampled data (`data/sampled/`) and extracted features (`data/processed/`) are already included, you can reproduce the 15 primary experiments, the 5 additional XGBoost experiments, and evaluation directly:

```bash
# Stage 1 (Optional — requires downloading raw MAGE train.csv & test.csv into data/raw/)
python scripts/run_preprocessing.py

# Stage 2 (Optional — re-extracts 63 dense features from data/sampled/*.csv)
python scripts/run_feature_extraction.py

# Stage 3a — Run all 15 primary experiments from data/processed/*.pkl
python scripts/run_experiments.py

# Stage 3b — Run the 5 additional XGBoost experiments on the same split
python scripts/run_xgboost.py

# Stage 4 — Compute 33 exact McNemar tests and generate all 21 core figures
python scripts/run_evaluation.py
```

For full stage-by-stage input/output details, see [`docs/workflow.md`](docs/workflow.md).

---

## 12. Results

### Primary 15 Experiments (from [`results/experiment_metrics/results_15_experiments.csv`](results/experiment_metrics/results_15_experiments.csv))

Evaluated on the `4,000`-text balanced test split (`2,000` Human / `2,000` AI):

| Exp. | Config | Classifier | Features | Accuracy (95% CI) | Precision | Recall | F1 | ROC-AUC |
|---:|---|---|---:|---|---:|---:|---:|---:|
| 1 | FC1 | LR | 14 | 0.7602 (0.7470–0.7733) | 0.8223 | 0.6640 | 0.7347 | 0.8257 |
| 2 | FC1 | SVM | 14 | 0.7630 (0.7497–0.7760) | 0.8338 | 0.6570 | 0.7349 | 0.8267 |
| 3 | FC1 | RF | 14 | 0.7993 (0.7875–0.8112) | 0.8345 | 0.7465 | 0.7881 | 0.8860 |
| 4 | FC2 | LR | 22 | 0.5975 (0.5830–0.6122) | 0.6087 | 0.5460 | 0.5756 | 0.6288 |
| 5 | FC2 | SVM | 22 | 0.5980 (0.5833–0.6125) | 0.6089 | 0.5480 | 0.5768 | 0.6290 |
| 6 | FC2 | RF | 22 | 0.7128 (0.6998–0.7268) | 0.7294 | 0.6765 | 0.7019 | 0.7954 |
| 7 | FC3 | LR | 27 | 0.5968 (0.5825–0.6120) | 0.6025 | 0.5685 | 0.5850 | 0.6216 |
| 8 | FC3 | SVM | 27 | 0.5950 (0.5807–0.6105) | 0.6019 | 0.5610 | 0.5807 | 0.6217 |
| 9 | FC3 | RF | 27 | 0.6920 (0.6775–0.7063) | 0.7023 | 0.6665 | 0.6839 | 0.7700 |
| 10 | FC4 | LR | 10,000 | 0.7040 (0.6898–0.7175) | 0.7227 | 0.6620 | 0.6910 | 0.7783 |
| 11 | FC4 | SVM | 10,000 | 0.6833 (0.6692–0.6980) | 0.6967 | 0.6490 | 0.6720 | 0.7567 |
| 12 | FC4 | RF | 10,000 | 0.7525 (0.7392–0.7660) | 0.7733 | 0.7145 | 0.7427 | 0.8261 |
| 13 | FC5 | LR | 10,063 | 0.8080 (0.7965–0.8190) | 0.8520 | 0.7455 | 0.7952 | 0.8827 |
| 14 | FC5 | SVM | 10,063 | 0.7863 (0.7737–0.7990) | 0.8120 | 0.7450 | 0.7771 | 0.8644 |
| **15** | **FC5** | **RF** | **10,063** | **0.8395** (0.8282–0.8500) | **0.8893** | **0.7755** | **0.8285** | **0.9082** |

### Additional XGBoost Experiments (from [`results/experiment_metrics/results_xgboost_experiments.csv`](results/experiment_metrics/results_xgboost_experiments.csv))

Evaluated on the **exact same `12,000` train / `4,000` test split and feature pipeline** (`SEED = 42`, pre-declared run order `FC1, FC5, FC2, FC3, FC4`):

| Run ID | Config | Classifier | Features | Accuracy (95% CI) | Precision | Recall | F1 | ROC-AUC | FPR |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| X1 | FC1 | XGBoost | 14 | 0.7960 (0.7832–0.8073) | 0.8264 | 0.7495 | 0.7861 | 0.8827 | 15.75% |
| X3 | FC2 | XGBoost | 22 | 0.7265 (0.7125–0.7410) | 0.7407 | 0.6970 | 0.7182 | 0.8075 | 24.40% |
| X4 | FC3 | XGBoost | 27 | 0.7047 (0.6895–0.7180) | 0.7127 | 0.6860 | 0.6991 | 0.7838 | 27.65% |
| X5 | FC4 | XGBoost | 10,000 | 0.7658 (0.7535–0.7788) | 0.7764 | 0.7465 | 0.7612 | 0.8510 | 21.50% |
| **X2** | **FC5** | **XGBoost** | **10,063** | **0.8578** (0.8477–0.8690) | **0.8925** | **0.8135** | **0.8512** | **0.9352** | **9.80%** |

**Key Takeaways:**
- **Best single feature configuration:** **FC1** (lexical & stylometric) outperformed all other single groups—including 10,000-term TF-IDF (`FC4`)—across all four classifiers (`LR`, `SVM`, `RF`, and `XGBoost`).
- **Best primary experiment:** **Experiment 15 (`FC5 + Random Forest`)** achieved **83.95% accuracy**, **0.8285 F1**, and **0.9082 ROC-AUC** (`FP = 193 / 2000`, `9.65%` FPR).
- **Best overall with additional XGBoost:** **`FC5 + XGBoost` (`X2`)** achieved **85.78% accuracy**, **0.8512 F1**, and **0.9352 ROC-AUC** (`FP = 196 / 2000`, `9.80%` FPR), outperforming `FC5 + Random Forest` by `+1.82` percentage points (McNemar `p = 9.12e-5`).
- **Linear vs. tree classifiers:** Both tree ensembles (`Random Forest` and `XGBoost`) outperformed `LR` and `SVM` across every configuration (`FC2` and `FC3` were near chance `~0.60` for linear models vs. `~0.69–0.73` for tree models).

*(Preserved FC5 leave-one-group-out ablation experiments and supplementary tables are documented in [`reports/supplementary/`](reports/supplementary/README.md).)*

---

## 13. Statistical Evaluation

- **95% Bootstrap Confidence Intervals:** Computed in both [`src/models/run_experiments.py`](src/models/run_experiments.py) and [`src/models/run_xgboost_experiments.py`](src/models/run_xgboost_experiments.py) using `1,000` percentile resamples (`SEED = 42`) of test predictions (reflects test-set sampling uncertainty only).
- **Exact McNemar Tests (Primary 15):** `33` pairwise exact two-sided binomial tests computed on [`results/predictions/test_predictions.csv`](results/predictions/test_predictions.csv) by [`src/evaluation/paired_tests.py`](src/evaluation/paired_tests.py) and saved in [`results/statistical_tests/mcnemar_tests.csv`](results/statistical_tests/mcnemar_tests.csv):
  - `RF` vs. `LR` and `RF` vs. `SVM`: `p < 0.001` across all 5 configurations.
  - `FC5` vs. `FC1`: `p < 0.001` (LR, RF) and `p = 0.00133` (SVM), all below the 33-test Bonferroni threshold (`~0.0015`).
  - `FC1` vs. `FC4`: `p < 0.001` for all three classifiers.
- **Exact McNemar Tests (XGBoost vs. Primary Classifiers):** Saved in [`results/experiment_metrics/results_xgboost_experiments.csv`](results/experiment_metrics/results_xgboost_experiments.csv):
  - `XGBoost` vs. `LR` and `SVM`: `p < 0.001` across all 5 configurations.
  - `XGBoost` vs. `RF`: clearly significant on `FC5` (`p = 9.12e-5`), non-significant on `FC1` (`p = 0.485`), and marginal on `FC2`–`FC4` (`p = 0.025–0.042`).

---

## 14. Research Limitations

Documented honestly from the code and [`audit/`](audit/README.md) evidence:
1. **Prompt-prefix overlap across splits:** MAGE continuation texts embed the human prompt prefix; `118 / 4,000` test texts (`2.95%`) share a 30-word prefix with a training-sample text (`audit/audit_D.txt`). The pipeline fits transformations on training data only, **but the dataset split is not completely free of prompt-prefix overlap**.
2. **In-domain evaluation only:** Train and test splits come from the same 10 domains and 27 older LLM generators; results do not demonstrate cross-domain or newer-LLM generalization.
3. **No 5% FPR threshold calibration:** All metrics use default classifier thresholds (`FC5_RF` FPR is `9.65%`, too high for unreviewed accusation).
4. **Unused validation split & fixed hyperparameters:** `valid.csv` was unused and no hyperparameter tuning was performed.
5. **No generator-wise stratification:** Stratified by domain and class only (`190–269` per generator in train; `41–92` in test).
6. **Single sample, single seed, no saved model files:** Only metrics, predictions, and feature weights/importances were saved.
7. **Report title discrepancy:** `reports/final_report.pdf` uses *"Feature Selection"* on its cover page, whereas the study compares *Feature Configurations*.

---

## 15. References

Literature PDFs are archived in [`docs/references/`](docs/references/README.md):
1. K. Przystalski et al., *"Stylometry recognizes human and LLM-generated texts in short samples,"* *Expert Systems with Applications*, vol. 296, Art. no. 129001, 2026.
2. Y. El Attar et al., *"A systematic analysis of linguistic features in AI-generated English text detection across domains and models,"* *Findings of IJCNLP-AACL 2026*, pp. 181–208, 2026.
3. S. K. Aityan et al., *"A lightweight approach to detection of AI-generated texts using stylometric features,"* arXiv:2511.21744v2, 2025 (preprint).
4. L. Dugan et al., *"RAID: A shared benchmark for robust evaluation of machine-generated text detectors,"* *ACL 2024*, pp. 12463–12492, 2024.
5. T. Kehkashan et al., *"AI-generated text detection: A comprehensive review of methods, datasets, and applications,"* *Computer Science Review*, vol. 58, Art. no. 100793, 2025.
6. Y. Li et al., *"MAGE: Machine-generated text detection in the wild,"* *ACL 2024*, pp. 36–53, 2024. Dataset: <https://huggingface.co/datasets/yaful/MAGE>.
7. T. Chen and C. Guestrin, *"XGBoost: A scalable tree boosting system,"* *Proc. 22nd ACM SIGKDD*, pp. 785–794, 2016 (additional XGBoost experiments).

---

## License

No `LICENSE` file has been added yet. Please choose an appropriate open-source license (e.g., MIT or Apache-2.0) before publishing if you wish to permit reuse.
