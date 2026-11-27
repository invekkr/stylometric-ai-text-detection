# Methodology

## 1. Dataset Selection & Sampling ([`src/data/prepare_data.py`](../src/data/prepare_data.py))

The project uses **MAGE** (*Machine-Generated Text Detection in the Wild*, `yaful/MAGE` on Hugging Face), which provides domain and generator tags encoded in its `src` column across 10 domains (`cmv`, `eli5`, `hswag`, `roct`, `sci_gen`, `squad`, `tldr`, `wp`, `xsum`, `yelp`) and 27 generators.

- **Label re-derivation:** MAGE's raw `label` uses `1 = human, 0 = machine`. The pipeline re-derives `label_ai` from `src` (`0 = human`, `1 = AI-generated`, positive class) and asserts exact consistency with MAGE's original label.
- **Continuation-prompt restriction:** Only human texts and machine `continuation` texts are retained (excluding `topical` and `specified` prompts).
- **Minimal cleaning:** Whitespace is normalized (`re.sub(r"\s+", " ", t).strip()`). Case, punctuation, and stop words are preserved because stylometric features rely on them.
- **Length filter:** Texts shorter than **30** whitespace-separated words are discarded.
- **Stratified balanced sampling (`SEED = 42`):**
  - Training split (`sample_train.csv`): **600** human + **600** AI per domain × 10 domains = **12,000 texts** (drawn from MAGE `train.csv`).
  - Test split (`sample_test.csv`): **200** human + **200** AI per domain × 10 domains = **4,000 texts** (drawn from MAGE `test.csv`).
  - Official `valid.csv` is unused because hyperparameters were fixed in advance.

## 2. Per-Document Feature Extraction ([`src/features/extract_features.py`](../src/features/extract_features.py))

Each document is processed independently with `spaCy` (`en_core_web_sm`, `ner` and `lemmatizer` disabled) and `textstat`, producing **63 dense features** partitioned into three disjoint groups:
- **FC1 (14 features):** Lexical richness & stylometric measures
- **FC2 (22 features):** Sentence-length, word-length, & punctuation measures
- **FC3 (27 features):** Readability indices, 17 Universal POS tag shares, lexical density, & mean dependency distance

Because each text is processed independently, no cross-document statistics are computed during extraction.

## 3. Leakage-Controlled Pipeline Design ([`src/models/run_experiments.py`](../src/models/run_experiments.py))

Each of the 15 experiments is encapsulated in a single scikit-learn `Pipeline` (`ColumnTransformer` -> classifier):
1. **Dense block (`FC1`, `FC2`, `FC3`, or `FC1+FC2+FC3`):**
   - `SimpleImputer(strategy="median")` fitted on training data only.
   - `StandardScaler()` fitted on training data only for **Logistic Regression** and **Linear SVM** (omitted for **Random Forest**, which is invariant to monotonic feature scaling).
2. **Sparse TF-IDF block (`FC4`, `FC5`):**
   - `TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5, max_features=10000, sublinear_tf=True)` fitted on training texts only.
3. **Combined (`FC5`):** Concatenates the 63 dense columns and 10,000 TF-IDF columns into 10,063 features without extra block re-weighting.

> **Important Audit Caveat:** While pipeline fitting (imputation, scaling, TF-IDF vocabulary, and model weights) is strictly restricted to the 12,000 training rows, the audit (`audit/audit_D.txt`) found that MAGE continuation texts embed the human prompt prefix, causing **118 of 4,000 test texts (2.95%)** to share a 30-word prefix with a training sample row. Therefore, the dataset split itself is **not** completely free of prompt-prefix overlap. See [`audit/README.md`](../audit/README.md).

## 4. Fixed Classifier Settings (`SEED = 42`)

### Primary Classifiers (15 Core Experiments — [`src/models/run_experiments.py`](../src/models/run_experiments.py))

| Classifier | Implementation | Fixed Settings | Score for ROC-AUC |
|---|---|---|---|
| **Logistic Regression (`LR`)** | `sklearn.linear_model.LogisticRegression` | `C=1.0`, L2 penalty, `lbfgs`, `max_iter=2000`, `random_state=42` | `predict_proba(X)[:, 1]` |
| **Linear SVM (`SVM`)** | `sklearn.svm.LinearSVC` | `C=1.0`, squared hinge loss, L2, `dual="auto"`, `max_iter=20000`, `random_state=42` | `decision_function(X)` |
| **Random Forest (`RF`)** | `sklearn.ensemble.RandomForestClassifier` | `n_estimators=200`, Gini impurity, `max_features="sqrt"`, unlimited depth, `random_state=42`, `n_jobs=-1` | `predict_proba(X)[:, 1]` |

### Additional Classifier (5 Additional Experiments — [`src/models/run_xgboost_experiments.py`](../src/models/run_xgboost_experiments.py))

| Classifier | Implementation | Fixed Settings | Score for ROC-AUC |
|---|---|---|---|
| **XGBoost (`XGBoost`)** | `xgboost.XGBClassifier` | `n_estimators=300`, `learning_rate=0.1`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=1`, `reg_lambda=1.0`, `tree_method="hist"`, `objective="binary:logistic"`, `eval_metric="logloss"`, `random_state=42`, `n_jobs=-1` | `predict_proba(X)[:, 1]` |

> **Consistency across primary & additional experiments:** XGBoost uses the exact same `features_train.pkl` (12,000 rows), `features_test.pkl` (4,000 rows), `feature_groups.json`, median imputation, and training-only TF-IDF pipeline (with no `StandardScaler`, since gradient-boosted trees are scale-invariant), with no hyperparameter tuning and no early stopping.
