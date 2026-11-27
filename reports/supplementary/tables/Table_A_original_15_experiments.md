| Exp. | Feature configuration | Config | Classifier | Accuracy (%) | Precision (%) | Recall (%) | F1 (%) | ROC-AUC (%) | FPR (%) | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Lexical & stylometric | FC1 | Logistic Regression | 76.02 | 82.23 | 66.40 | 73.47 | 82.57 | 14.35 | ORIGINAL study |
| 2 | Lexical & stylometric | FC1 | Linear SVM | 76.30 | 83.38 | 65.70 | 73.49 | 82.67 | 13.10 | ORIGINAL study |
| 3 | Lexical & stylometric | FC1 | Random Forest | 79.92 | 83.45 | 74.65 | 78.81 | 88.60 | 14.80 | ORIGINAL study |
| 4 | Sentence length & punctuation | FC2 | Logistic Regression | 59.75 | 60.87 | 54.60 | 57.56 | 62.88 | 35.10 | ORIGINAL study |
| 5 | Sentence length & punctuation | FC2 | Linear SVM | 59.80 | 60.89 | 54.80 | 57.68 | 62.90 | 35.20 | ORIGINAL study |
| 6 | Sentence length & punctuation | FC2 | Random Forest | 71.28 | 72.94 | 67.65 | 70.19 | 79.54 | 25.10 | ORIGINAL study |
| 7 | Readability & POS | FC3 | Logistic Regression | 59.67 | 60.25 | 56.85 | 58.50 | 62.16 | 37.50 | ORIGINAL study |
| 8 | Readability & POS | FC3 | Linear SVM | 59.50 | 60.19 | 56.10 | 58.07 | 62.17 | 37.10 | ORIGINAL study |
| 9 | Readability & POS | FC3 | Random Forest | 69.20 | 70.23 | 66.65 | 68.39 | 77.00 | 28.25 | ORIGINAL study |
| 10 | TF-IDF | FC4 | Logistic Regression | 70.40 | 72.27 | 66.20 | 69.10 | 77.83 | 25.40 | ORIGINAL study |
| 11 | TF-IDF | FC4 | Linear SVM | 68.33 | 69.67 | 64.90 | 67.20 | 75.67 | 28.25 | ORIGINAL study |
| 12 | TF-IDF | FC4 | Random Forest | 75.25 | 77.33 | 71.45 | 74.27 | 82.61 | 20.95 | ORIGINAL study |
| 13 | Combined (FC1+FC2+FC3+FC4) | FC5 | Logistic Regression | 80.80 | 85.20 | 74.55 | 79.52 | 88.27 | 12.95 | ORIGINAL study |
| 14 | Combined (FC1+FC2+FC3+FC4) | FC5 | Linear SVM | 78.62 | 81.20 | 74.50 | 77.71 | 86.44 | 17.25 | ORIGINAL study |
| 15 | Combined (FC1+FC2+FC3+FC4) | FC5 | Random Forest | 83.95 | 88.93 | 77.55 | 82.85 | 90.82 | 9.65 | ORIGINAL study |
