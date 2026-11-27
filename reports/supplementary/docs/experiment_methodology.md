# Methodology of the additional experiments

Everything in `Additional_Experiments/` was produced by the scripts in `Source_Code/`. The original project (`../project`) was only **read**.

## What was reused unchanged from the original project (read-only)
| Item | Original file read |
|---|---|
| Train / test texts with extracted features (12,000 / 4,000, 50% AI each, 10 MAGE domains) | `project/data/features_train.pkl`, `features_test.pkl` |
| Feature-group definitions (FC1 = 14, FC2 = 22, FC3 = 27 features) | `project/outputs/feature_groups.json` |
| Original results, used only for comparison tables and reproduction checks | `project/outputs/results_15_experiments.csv`, `test_predictions.csv` |

SHA-256 hashes of these inputs are written at the top of each `execution_log.txt`.
Labels: `label_ai` = 1 for AI-generated (positive class), 0 for human-written (as in the original project).

## Pipeline (copy of the original logic, `supporting_scripts.py: build_pipeline`)
1. Median imputation of the 63 dense features (fitted on training data only).
2. Standardisation only for linear models (not used here: Random Forest and XGBoost are tree-based).
3. TF-IDF, fitted on training texts only: unigrams + bigrams, lower-case, `min_df=5`, `max_features=10000`, `sublinear_tf=True`.
4. Classifier.
The whole thing is one scikit-learn `Pipeline`, so `fit` sees only the training split.

## Experiment 1 - XGBoost (`xgboost_experiments.py`)
- Configurations run (pre-declared order): FC1, FC5, FC2, FC3, FC4 - all five completed.
- Fixed hyper-parameters (not tuned): `n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0, tree_method=hist, objective=binary:logistic, eval_metric=logloss, random_state=42, n_jobs=-1`. No early stopping; the test set was not used for any choice.
- Software: Python 3.12.11, xgboost 3.4.1, scikit-learn 1.9.1, pandas 3.1.2, NumPy 2.5.5, SciPy 1.18.1 (also in the log).
- Outputs: metrics, confusion matrix, FPR, bootstrap CIs (1,000 resamples, seed 42), McNemar tests against the *original* LR / SVM / RF predictions on the same 4,000 test texts.

## Experiment 2 - Feature ablation (`feature_ablation.py`)
FC5 = FC1 (14) + FC2 (22) + FC3 (27) + FC4 (TF-IDF, 10,000 terms) = 10,063 columns. Classifier: Random Forest, 200 trees, `random_state=42`, same as the original FC5 experiment.

| Experiment | Columns kept | Features |
|---|---|---|
| FC5 baseline | FC1+FC2+FC3+FC4 | 10,063 |
| without FC1 | FC2+FC3+FC4 | 10,049 |
| without FC2 | FC1+FC3+FC4 | 10,041 |
| without FC3 | FC1+FC2+FC4 | 10,036 |
| without FC4 | FC1+FC2+FC3 | 63 |

- Removal is done by dropping a whole named block of column names; the resulting column counts are checked against the expected values (they match).
- The baseline re-run reproduces the original FC5 + Random Forest predictions on all 4,000 test texts (identical).
- Additional robustness check: each configuration is also run with Random Forest seeds 43-46 (five seeds in total). This varies only the classifier's randomness, not the data.
- Δ accuracy / Δ F1 / Δ AUC relative to the baseline are computed from the seed-42 runs; exact McNemar tests compare each ablated model with the baseline.

## Sensitivity analysis (not a change of the split)
118 of 4,000 test texts share their first 30 words with a training-sample text (found in the original audit; MAGE continuation texts contain the human prompt). Metrics were recomputed excluding those rows (`sensitivity_excluding_prefix_overlap.csv`). Training and the main results still use the unchanged split.

## Metrics
Accuracy, precision, recall, F1, ROC-AUC (probability for RF/XGBoost), confusion matrix, FPR = FP/(FP+TN), 95% bootstrap CI for accuracy and F1 (percentile, 1,000 resamples), exact McNemar test. Default decision threshold; no threshold tuning.

## How to re-run (writes only inside `Additional_Experiments/`)
```
cd Additional_Experiments/Source_Code
python feature_ablation.py        # ~2 min
python xgboost_experiments.py     # ~1 min (needs xgboost; on macOS also `brew install libomp`)
python verify_results.py
python make_tables_figures.py
python build_supplementary_docx.py
```
