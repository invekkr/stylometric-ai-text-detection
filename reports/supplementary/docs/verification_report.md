# Verification report - additional experiments

## 1. Were the originals touched?
A SHA-256 snapshot of **all 98 files** of the original deliverables (project folder, original report DOCX/PDF, `Minor_Project_Experiment_Files/` and its ZIP, the uploaded papers) was taken **before** any additional work and compared **after** all work was finished.
Result: `diff` empty - **all 98 files are byte-identical** (report DOCX/PDF, source code, data, results, logs, ZIP). Python `__pycache__` interpreter caches were excluded from the comparison. The additional scripts only read the original files (`supporting_scripts.safe_write_path` refuses any path outside `Additional_Experiments/`).

## 2. Which experiments ran?
| Planned | Status | Evidence |
|---|---|---|
| Ablation: FC5 baseline, without FC1 / FC2 / FC3 / FC4 (5 runs x 5 seeds each) | **All completed** | `Feature_Ablation_Results/execution_log.txt`, `results.csv` |
| XGBoost: FC1, FC5 (priority) | **Completed** | `XGBoost_Results/execution_log.txt` |
| XGBoost: FC2, FC3, FC4 (optional extension) | **Completed** | same |
| Failed / skipped | **None** | log lines "FAILED experiments: none" |
Dependency note: `xgboost` was installed with pip and needed `brew install libomp` (OpenMP runtime) on macOS; this is a system-level install and does not touch the project.

## 3. Checks performed
- Every metric (accuracy, precision, recall, F1, ROC-AUC, FPR, confusion counts) in both `results.csv` files was **recomputed from the saved `predictions.csv`** (labels, hard predictions, scores): maximum difference 0.0 for all 10 experiments.
- The test labels in both new prediction files are identical to the original test split's labels.
- The ablation **baseline reproduces the original FC5 + Random Forest predictions exactly** (4,000/4,000 texts), and the best original result (83.95 / 88.93 / 77.55 / 82.85 / 90.82) matches the figures in the task brief.
- Ablation feature counts match expectations (10,063; 10,049; 10,041; 10,036; 63).
- The DOCX tables S2 (original, 15 rows), S3 (XGBoost, 5 rows) and S5 (ablation, 5 rows) were compared cell by cell with the CSV files: 0 mismatches. All numbers in the DOCX text are generated from the CSV files by `build_supplementary_docx.py`.
- Figures: Figures S1-S3 are drawn directly from the CSV files by `make_tables_figures.py`; the printed bar labels were inspected and match the tables (e.g. 83.95, 78.38 (-5.58), 83.20 (-0.75), 83.85 (-0.10), 84.20 (+0.25)).
- No figure or table is shown for an experiment that did not run.

## 4. What was NOT verified / caveats
- The checks above were carried out by the same assistant that wrote the scripts; re-running `Source_Code/*.py` yourself is the independent check.
- Randomness: results are reproducible with the stated seeds on this machine and package versions; other versions of scikit-learn/XGBoost may give slightly different numbers.
- Leakage: shared source prompts between train and test were **not** removed (see `limitations.md`); only a sensitivity analysis was done.

## 5. Verbatim output of `Source_Code/verify_results.py`
```
[original, read-only] best existing experiment: FC5+RF: acc=0.8395 P=0.8893 R=0.7755 F1=0.8285 AUC=0.9082   (task brief: 83.95 / 88.93 / 77.55 / 82.85 / 90.82)
[original] matches brief: True  | n experiments in original file: 15

[ablation] 5 result rows; prediction file rows=4000; labels identical to original test split: True
   FC5 (all groups, baseline)       acc=0.8395 F1=0.8285 AUC=0.9082 CM=[1807,193,449,1551]  max|diff vs results.csv|=0.0e+00
   FC5 without FC1                  acc=0.7837 F1=0.7763 AUC=0.8614 CM=[1634,366,499,1501]  max|diff vs results.csv|=0.0e+00
   FC5 without FC2                  acc=0.8320 F1=0.8202 AUC=0.9029 CM=[1795,205,467,1533]  max|diff vs results.csv|=0.0e+00
   FC5 without FC3                  acc=0.8385 F1=0.8260 AUC=0.9091 CM=[1821,179,467,1533]  max|diff vs results.csv|=0.0e+00
   FC5 without FC4                  acc=0.8420 F1=0.8332 AUC=0.9203 CM=[1789,211,421,1579]  max|diff vs results.csv|=0.0e+00
   -> maximum difference between recomputed and stored metrics: 0.00e+00  (PASS)
[ablation] baseline predictions identical to ORIGINAL FC5_RF predictions (4000/4000 texts): True
[ablation] feature counts: FC5 (all groups, baseline): 10063, FC5 without FC1: 10049, FC5 without FC2: 10041, FC5 without FC3: 10036, FC5 without FC4: 63
[ablation] expected counts (10063 minus removed block; w/o FC4 = 63): MATCH

[xgboost] 5 result rows; prediction file rows=4000; labels identical to original test split: True
   FC1_XGB                          acc=0.7960 F1=0.7861 AUC=0.8827 CM=[1685,315,501,1499]  max|diff vs results.csv|=0.0e+00
   FC5_XGB                          acc=0.8578 F1=0.8512 AUC=0.9352 CM=[1804,196,373,1627]  max|diff vs results.csv|=0.0e+00
   FC2_XGB                          acc=0.7265 F1=0.7182 AUC=0.8075 CM=[1512,488,606,1394]  max|diff vs results.csv|=0.0e+00
   FC3_XGB                          acc=0.7047 F1=0.6991 AUC=0.7838 CM=[1447,553,628,1372]  max|diff vs results.csv|=0.0e+00
   FC4_XGB                          acc=0.7658 F1=0.7612 AUC=0.8510 CM=[1570,430,507,1493]  max|diff vs results.csv|=0.0e+00
   -> maximum difference between recomputed and stored metrics: 0.00e+00  (PASS)

[xgboost] configurations that ran: FC1, FC5, FC2, FC3, FC4
```
