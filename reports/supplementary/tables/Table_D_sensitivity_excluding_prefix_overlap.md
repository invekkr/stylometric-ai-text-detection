| Experiment | Classifier | Acc, all 4000 (%) | Acc, 3882 rows (%) | Change (pts) | F1, all 4000 (%) | F1, 3882 rows (%) |
|---|---|---|---|---|---|---|
| FC5 (all groups, baseline) | Random Forest | 83.95 | 83.87 | -0.08 | 82.85 | 82.26 |
| FC5 without FC1 | Random Forest | 78.38 | 78.10 | -0.27 | 77.63 | 76.71 |
| FC5 without FC2 | Random Forest | 83.20 | 83.13 | -0.07 | 82.02 | 81.41 |
| FC5 without FC3 | Random Forest | 83.85 | 83.77 | -0.08 | 82.60 | 81.98 |
| FC5 without FC4 | Random Forest | 84.20 | 84.21 | +0.01 | 83.32 | 82.86 |
| FC1 + XGBoost | XGBoost | 79.60 | 79.50 | -0.10 | 78.61 | 77.90 |
| FC5 + XGBoost | XGBoost | 85.78 | 85.60 | -0.17 | 85.12 | 84.48 |
| FC2 + XGBoost | XGBoost | 72.65 | 72.39 | -0.26 | 71.82 | 70.81 |
| FC3 + XGBoost | XGBoost | 70.47 | 70.32 | -0.15 | 69.91 | 69.05 |
| FC4 + XGBoost | XGBoost | 76.58 | 76.20 | -0.38 | 76.12 | 75.05 |
