# Verification Audit & Known Limitations

This directory preserves the original verification audit artifacts and evidence logs created during project review. They are preserved **unchanged** as historical evidence and must be read critically rather than treated as unquestionable proof.

## Audit Files

| File | Contents |
|---|---|
| [`AUDIT_PROMPT_AND_RESPONSE.md`](AUDIT_PROMPT_AND_RESPONSE.md) | Full Parts A–I audit prompt and self-audit response |
| [`audit_A.txt`](audit_A.txt) | Verification of raw MAGE row counts, domain/prompt distributions, and sampled split quotas |
| [`audit_BG.txt`](audit_BG.txt) | Report table vs. CSV checks, methodology checks, 5% FPR evidence check, and terminology audit |
| [`audit_C.txt`](audit_C.txt) | Independent metric recomputation, full pipeline re-run check, bootstrap CI & McNemar checks |
| [`audit_D.txt`](audit_D.txt) | Exact duplicate and `K=12` / `K=30` word-prefix overlap checks across raw and sampled splits |
| [`audit_D2.txt`](audit_D2.txt) | Impact of the 118 shared-prefix test rows on model accuracy and prompt-echo length stats |
| [`Missing_Files.txt`](Missing_Files.txt) | Inventory of project artifacts that were never created (e.g., saved models, notebooks, feature timing log) |

---

## Epistemic Distinction: Verified vs. Previously Audited vs. Unverified

1. **Verified Implementation Details (Directly Observed in Code & Saved Outputs During Restructuring):**
   - `src/models/run_experiments.py` uses one `ColumnTransformer` + classifier scikit-learn `Pipeline` per experiment (`SimpleImputer(strategy="median")`, `StandardScaler()` for LR/SVM only, `TfidfVectorizer` on `"text"`).
   - `src/data/prepare_data.py` derives `label_ai` (`0=human, 1=AI`) from `src`, filters to human + `continuation` prompts and `>= 30` whitespace words, and draws 600/class/domain (train = 12,000) and 200/class/domain (test = 4,000) with `SEED = 42`.
   - `results/experiment_metrics/results_15_experiments.csv`, `logs/run_log.txt`, `results/predictions/test_predictions.csv`, `results/statistical_tests/mcnemar_tests.csv`, and `data/metadata/dataset_stats.json` are mutually consistent and preserved byte-identical from the original ZIP.
   - `valid.csv` is not referenced by any script in `src/`.

2. **Previously Audited Findings (Recorded in `audit/*.txt`, Not Re-Executed During This Restructuring):**
   - Full re-training from the pickles in `audit_C.txt` (reported 0 prediction diffs and 0.0 AUC diff).
   - Duplicate and prefix-overlap counts on the raw MAGE files in `audit_D.txt` and `audit_D2.txt`:
     - Raw files: 145 texts appeared >1 time across full splits, 65 across >1 split, 1 conflicting label.
     - Sampled files: **0 exact duplicates** between `sample_train.csv` and `sample_test.csv`, **but** **118 of 4,000 test texts (2.95%)** share their first 30 words with a training sample row (116 AI, 2 human), because MAGE continuation prompts embed the human-written prompt prefix.
     - On those 118 shared-prefix rows, `FC4_RF` scored 0.881 vs. 0.749 on the remaining rows (~0.4 percentage-point effect on overall accuracy).
   - `29.7%` (1,781 of 6,000) of sampled AI training texts have `<= 60` words (so a 30-word human prefix forms at least half of the text).

3. **Unverified Claims (Flagged by the Audit):**
   - *"Feature extraction took a few minutes"*: no timing log was recorded for `extract_features.py`.
   - Pre-declaration of fixed settings cannot be independently proved beyond source timestamps.
   - Speculation in Section 4.2.2 of the report comparing MAGE difficulty to Kaggle essays (Kaggle was not tested).
   - Self-audit caveat: the original audit was performed by the same assistant that built the initial Fable project (`AUDIT_PROMPT_AND_RESPONSE.md`, lines 208–209).

4. **Known Project Limitations:**
   - **Not completely leakage-free:** Although TF-IDF, imputation, and scaling were fitted strictly on `sample_train.csv` inside `Pipeline`, **prompt-prefix overlap across splits** exists (118/4,000 test rows) and no prompt-grouped split was performed.
   - **Original raw MAGE CSVs omitted from GitHub repo:** Due to size (`train.csv` is 403.7 MB), raw files are not stored in this repository (`data/raw/README.md`).
   - **Validation split (`valid.csv`) unused:** No hyperparameter tuning or threshold calibration was performed.
   - **No 5% FPR threshold calibration:** All reported metrics use the default decision threshold (`0.5` probability or `0` SVM margin); the best model (`FC5_RF`) has a 9.65% FPR.
   - **No trained `.joblib` / `.pkl` model files saved:** Only predictions, metrics, confusion matrices, ROC points, and feature importances/coefficients were saved.
   - **No Jupyter notebooks included:** Entire pipeline consists of Python scripts.
   - **No generator-wise stratification:** Stratified by domain and class only (`190–269` per generator in train; `41–92` in test).
   - **Report title terminology discrepancy:** `reports/final_report.pdf` uses *"Feature Selection"* on its cover/prelims while the body and actual methodology compare *Feature Configurations* (`FC1`–`FC5`).
   - **Feature overlap:** `pos_punct` (FC3) overlaps with FC2 punctuation features, and `lexical_density` (FC3) is derived from POS proportions.
