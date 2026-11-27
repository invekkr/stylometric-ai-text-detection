# Experimental Design & Complete Experiment Reference

## 1. Primary 15 Experiments (`5 × 3`)

Executed centrally by [`src/models/run_experiments.py`](../src/models/run_experiments.py) under fixed conditions (`SEED = 42`, 12,000 train texts, 4,000 test texts).

| Exp. | ID | Feature Config | Classifier | Features | Accuracy | 95% Acc CI | Precision | Recall | F1 | ROC-AUC | Fit Time (s) |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | `FC1_LR` | FC1 | Logistic Regression | 14 | 0.7602 | 0.7470–0.7733 | 0.8223 | 0.6640 | 0.7347 | 0.8257 | 0.050 |
| 2 | `FC1_SVM` | FC1 | Linear SVM | 14 | 0.7630 | 0.7497–0.7760 | 0.8338 | 0.6570 | 0.7349 | 0.8267 | 0.029 |
| 3 | `FC1_RF` | FC1 | Random Forest | 14 | 0.7993 | 0.7875–0.8112 | 0.8345 | 0.7465 | 0.7881 | 0.8860 | 0.535 |
| 4 | `FC2_LR` | FC2 | Logistic Regression | 22 | 0.5975 | 0.5830–0.6122 | 0.6087 | 0.5460 | 0.5756 | 0.6288 | 0.024 |
| 5 | `FC2_SVM` | FC2 | Linear SVM | 22 | 0.5980 | 0.5833–0.6125 | 0.6089 | 0.5480 | 0.5768 | 0.6290 | 0.031 |
| 6 | `FC2_RF` | FC2 | Random Forest | 22 | 0.7128 | 0.6998–0.7268 | 0.7294 | 0.6765 | 0.7019 | 0.7954 | 0.343 |
| 7 | `FC3_LR` | FC3 | Logistic Regression | 27 | 0.5968 | 0.5825–0.6120 | 0.6025 | 0.5685 | 0.5850 | 0.6216 | 0.033 |
| 8 | `FC3_SVM` | FC3 | Linear SVM | 27 | 0.5950 | 0.5807–0.6105 | 0.6019 | 0.5610 | 0.5807 | 0.6217 | 0.067 |
| 9 | `FC3_RF` | FC3 | Random Forest | 27 | 0.6920 | 0.6775–0.7063 | 0.7023 | 0.6665 | 0.6839 | 0.7700 | 0.490 |
| 10 | `FC4_LR` | FC4 | Logistic Regression | 10,000 | 0.7040 | 0.6898–0.7175 | 0.7227 | 0.6620 | 0.6910 | 0.7783 | 2.700 |
| 11 | `FC4_SVM` | FC4 | Linear SVM | 10,000 | 0.6833 | 0.6692–0.6980 | 0.6967 | 0.6490 | 0.6720 | 0.7567 | 2.893 |
| 12 | `FC4_RF` | FC4 | Random Forest | 10,000 | 0.7525 | 0.7392–0.7660 | 0.7733 | 0.7145 | 0.7427 | 0.8261 | 3.639 |
| 13 | `FC5_LR` | FC5 | Logistic Regression | 10,063 | 0.8080 | 0.7965–0.8190 | 0.8520 | 0.7455 | 0.7952 | 0.8827 | 3.700 |
| 14 | `FC5_SVM` | FC5 | Linear SVM | 10,063 | 0.7863 | 0.7737–0.7990 | 0.8120 | 0.7450 | 0.7771 | 0.8644 | 6.242 |
| 15 | `FC5_RF` | FC5 | Random Forest | 10,063 | 0.8395 | 0.8282–0.8500 | 0.8893 | 0.7755 | 0.8285 | 0.9082 | 4.182 |

---

## 2. Additional XGBoost Experiments (`X1`–`X5`)

Executed separately by [`src/models/run_xgboost_experiments.py`](../src/models/run_xgboost_experiments.py) on the **exact same 12,000 / 4,000 train/test split and feature pipeline** (`SEED = 42`, pre-declared run order `FC1, FC5, FC2, FC3, FC4`).

| Run ID | Key | Feature Config | Classifier | Features | Accuracy | 95% Acc CI | Precision | Recall | F1 | ROC-AUC | Fit+Pred (s) |
|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| X1 | `FC1_XGB` | FC1 | XGBoost | 14 | 0.7960 | 0.7832–0.8073 | 0.8264 | 0.7495 | 0.7861 | 0.8827 | 0.671 |
| X2 | `FC5_XGB` | FC5 | XGBoost | 10,063 | **0.8578** | 0.8477–0.8690 | **0.8925** | **0.8135** | **0.8512** | **0.9352** | 19.007 |
| X3 | `FC2_XGB` | FC2 | XGBoost | 22 | 0.7265 | 0.7125–0.7410 | 0.7407 | 0.6970 | 0.7182 | 0.8075 | 0.701 |
| X4 | `FC3_XGB` | FC3 | XGBoost | 27 | 0.7047 | 0.6895–0.7180 | 0.7127 | 0.6860 | 0.6991 | 0.7838 | 0.713 |
| X5 | `FC4_XGB` | FC4 | XGBoost | 10,000 | 0.7658 | 0.7535–0.7788 | 0.7764 | 0.7465 | 0.7612 | 0.8510 | 19.659 |

For per-configuration details and result locations, see [`experiments/README.md`](../experiments/README.md) and [`experiments/additional_xgboost/README.md`](../experiments/additional_xgboost/README.md).
