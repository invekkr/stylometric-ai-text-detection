# Dataset Documentation

This directory stores all dataset artifacts for the project, cleanly separated by processing stage.

## Directory Layout

| Path | Description | Size | Included in Repo |
|---|---|---:|:---:|
| [`raw/`](raw/README.md) | Original MAGE CSV files (`train.csv`, `valid.csv`, `test.csv`) | ~548 MB total | No (see [raw/README.md](raw/README.md)) |
| [`sampled/train/sample_train.csv`](sampled/train/sample_train.csv) | Balanced working training split (12,000 texts) | 16.0 MB | Yes |
| [`sampled/test/sample_test.csv`](sampled/test/sample_test.csv) | Balanced working test split (4,000 texts) | 5.3 MB | Yes |
| [`processed/features_train.pkl`](processed/features_train.pkl) | Training texts + 63 extracted dense features | 22.4 MB | Yes |
| [`processed/features_test.pkl`](processed/features_test.pkl) | Test texts + 63 extracted dense features | 7.5 MB | Yes |
| [`metadata/dataset_stats.json`](metadata/dataset_stats.json) | Filtering and sampling counts from `prepare_data.py` | 370 B | Yes |
| [`metadata/feature_groups.json`](metadata/feature_groups.json) | Exact feature column lists for FC1, FC2, and FC3 | 1.5 KB | Yes |

---

## 1. What Is MAGE?

**MAGE** (*Machine-Generated Text Detection in the Wild*, Li et al., ACL 2024) is a public benchmark of human-written and LLM-generated English texts across **10 domains** and **27 generator models** (from 7 model families).

- **Official source:** <https://huggingface.co/datasets/yaful/MAGE>
- **Domains (10):** `cmv`, `eli5`, `hswag`, `roct`, `sci_gen`, `squad`, `tldr`, `wp`, `xsum`, `yelp`
- **Raw split sizes inspected during the audit (`audit/audit_A.txt`):**
  - `train.csv`: 319,071 rows (93,318 human; 225,753 machine)
  - `valid.csv`: 56,792 rows (28,799 human; 27,993 machine) — **not used** in the 15 experiments
  - `test.csv`: 56,819 rows (28,741 human; 28,078 machine)
  - Total raw rows: 432,682

## 2. Why the Original MAGE Files Are Not Included

The raw MAGE files total roughly **548 MB** (`train.csv` alone is ~404 MB), which exceeds GitHub's **100 MB per-file limit**. Therefore:
- Raw CSVs are excluded from version control (`.gitignore` ignores `data/raw/*.csv`).
- The exact balanced **sampled CSVs** (`16.0 MB` + `5.3 MB`) and **extracted feature pickles** (`22.4 MB` + `7.5 MB`) are included so that all 15 experiments, statistical tests, and figures can be reproduced directly without re-downloading or re-parsing the full raw corpus.
- To reproduce the sampling stage from scratch, follow [data/raw/README.md](raw/README.md).

## 3. Label Mapping (Important)

MAGE's original `label` column uses the opposite convention from this project. Do **not** alter or reverse this mapping silently:

| Source / Context | Value `0` | Value `1` |
|---|---|---|
| **MAGE raw `label` column** | Machine-generated | Human-written |
| **Project `label_ai` column** | **Human-written** (`HUMAN = 0`) | **AI-generated** (`AI = 1`, positive class) |

In [`src/data/prepare_data.py`](../src/data/prepare_data.py), labels are derived directly from the `src` column (`is_human = d.src.str.contains("_human")`, `label_ai = (~d.is_human).astype(int)`) and verified with `assert ((d.label == 1) == d.is_human).all()`.

## 4. Sampling, Filtering, and Prompt Selection

The working sample is constructed in [`src/data/prepare_data.py`](../src/data/prepare_data.py) using `SEED = 42`:

1. **Continuation-prompt filtering:** Only human texts and machine texts produced with the `continuation` prompt type (`_machine_continuation_`) are retained (excluding `topical` and `specified` prompts), following El Attar et al. so prompt type is not an uncontrolled source of variation.
   - Available after filter: **288,157** (train) / **52,967** (test).
2. **Whitespace normalization:** Repeated whitespace is collapsed to a single space (`re.sub(r"\s+", " ", t).strip()`). Case, punctuation, and stop words are **preserved** because stylometric features depend on them.
3. **Minimum 30-word filter:** Texts with fewer than **30** whitespace-separated words (`n_words_raw >= 30`) are discarded because lexical-diversity, sentence-variation, and readability metrics are unstable on very short texts.
   - Remaining after `>= 30` words filter: **278,758** (train) / **49,924** (test).
4. **Stratified balanced sampling:**
   - **Training (`sample_train.csv`):** 600 human + 600 AI per domain × 10 domains = **12,000 texts** (6,000 human, 6,000 AI).
   - **Testing (`sample_test.csv`):** 200 human + 200 AI per domain × 10 domains = **4,000 texts** (2,000 human, 2,000 AI).
   - **Columns saved:** `text`, `label_ai`, `domain`, `generator`, `src`.

## 5. What the `.pkl` Files Contain

[`src/features/extract_features.py`](../src/features/extract_features.py) processes each document independently using `spaCy` (`en_core_web_sm`, with `ner` and `lemmatizer` disabled) and `textstat`, appending **63 numeric features** to the 5 columns of `sample_train.csv` / `sample_test.csv`:

- `features_train.pkl`: pandas `DataFrame` of shape `(12000, 68)`
- `features_test.pkl`: pandas `DataFrame` of shape `(4000, 68)`

Breakdown of the 63 dense columns (listed in [`metadata/feature_groups.json`](metadata/feature_groups.json)):
- **FC1 (14 features):** Lexical richness & stylometric measures (`ttr`, `root_ttr_guiraud`, `log_ttr_herdan`, `mattr_50`, `yule_k`, `hapax_ratio`, `dis_legomena_ratio`, `hapax_type_ratio`, `word_entropy`, `stopword_ratio`, `long_word_ratio`, `capitalised_word_ratio`, `digit_char_ratio`, `uppercase_char_ratio`)
- **FC2 (22 features):** Sentence-length, word-length, and punctuation measures
- **FC3 (27 features):** Readability scores, 17 Universal POS tag proportions, `lexical_density`, and `mean_dependency_distance`

*(FC4 TF-IDF features are **not** stored in the `.pkl` files; they are fitted dynamically inside the scikit-learn `Pipeline` on the training split only in [`src/models/run_experiments.py`](../src/models/run_experiments.py).)*

## 6. Known Data Limitations (From Audit Evidence)

As documented in [`audit/README.md`](../audit/README.md) and [`audit/AUDIT_PROMPT_AND_RESPONSE.md`](../audit/AUDIT_PROMPT_AND_RESPONSE.md):
- **Validation split unused:** `valid.csv` was not used because hyperparameters were fixed in advance.
- **No generator-wise stratification:** Sampling stratified by domain and class only; AI generator counts vary (190–269 in train, 41–92 in test).
- **Prompt-echo & prefix overlap:** MAGE continuation texts begin with the human-written prompt; 118 of 4,000 sampled test rows (2.95%) share a 30-word prefix with a sampled training row.
