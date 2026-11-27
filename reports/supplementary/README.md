# Supplementary Experiments (Extension Study)

> **Important Distinction:** The core minor project consists of **exactly 15 experiments** (`FC1`–`FC5` × `Logistic Regression`, `Linear SVM`, `Random Forest`) documented in [`experiments/README.md`](../../experiments/README.md). Everything in this `supplementary/` folder is an **additional follow-up study** preserved from the original project archive. It reads the core project's `data/processed/` and `results/` read-only and does **not** alter any core experiment results.

## Contents

- [`Additional_Experimental_Study.docx`](Additional_Experimental_Study.docx) — Supplementary study document covering both XGBoost (`FC1`–`FC5`) and `FC5` ablation
- [`docs/`](docs/) — Methodology (`experiment_methodology.md`), limitations (`limitations.md`), and verification reports (`verification_report.md`, `verification_output.txt`)
- [`src/`](src/) — Supplementary analysis scripts (`supporting_scripts.py`, `feature_ablation.py`, `verify_results.py`, `make_tables_figures.py`, `build_supplementary_docx.py`). *(The XGBoost runner lives in [`src/models/run_xgboost_experiments.py`](../../src/models/run_xgboost_experiments.py) and its outputs live directly under [`results/`](../../results/README.md) and [`logs/`](../../logs/xgboost_run_log.txt).)*
- [`results/feature_ablation/`](results/feature_ablation/) — `FC5` leave-one-group-out ablation metrics, 5-seed summary, predictions, log, and sensitivity CSV
- [`tables/`](tables/) — Tables A, B, B2, C, C2, D in CSV and Markdown
- [`figures/`](figures/) — Ablation figures (`Figure_2_ablation_accuracy.png`, `Figure_3_ablation_f1.png`); XGBoost comparison figure is at [`results/figures/fig_xgboost_classifier_comparison.png`](../../results/figures/fig_xgboost_classifier_comparison.png)

## Key Supplementary Findings (From Saved Tables)

1. **Leave-One-Group-Out Ablation on `FC5_RF` (`tables/Table_C_feature_ablation.md`):**
   - Baseline `FC5` (10,063 features): **83.95%** accuracy
   - Removing `FC1`: drops to **78.38%** (`-5.58` pts, McNemar `p < 0.001`)
   - Removing `FC2`: **83.20%** (`-0.75` pts, `p = 0.056`)
   - Removing `FC3`: **83.85%** (`-0.10` pts, `p = 0.838`)
   - Removing `FC4` (TF-IDF, keeping only 63 dense features): **84.20%** (`+0.25` pts, `p = 0.603`, ROC-AUC `92.03%`)
2. **XGBoost Comparison (`tables/Table_B_xgboost_vs_original_classifiers.md`):**
   - `FC5 + XGBoost`: **85.78%** accuracy, **85.12%** F1, **93.52%** ROC-AUC
3. **Prefix-Overlap Sensitivity (`tables/Table_D_sensitivity_excluding_prefix_overlap.md`):**
   - Excluding the 118 test rows sharing a 30-word prefix with training texts changes accuracy by `< 0.4` percentage points across all supplementary runs.
