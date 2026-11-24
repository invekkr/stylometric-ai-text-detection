"""Step 5-9: the 15 experiments (5 feature configurations x 3 classifiers).

Leakage control: every experiment is ONE scikit-learn Pipeline (imputer -> scaler / TF-IDF ->
classifier). Pipeline.fit() sees only the training split; the test split is only passed to
predict()/predict_proba()/decision_function(). Hyper-parameters are fixed in advance.
"""
import json
from pathlib import Path
import sys
import time

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import (
    AI,
    BOOTSTRAP_RESAMPLES,
    CONFUSION_MATRICES_FILE,
    FEATURE_EFFECT_SIZES_FILE,
    FEATURE_GROUPS_FILE,
    FEATURES_TEST_FILE,
    FEATURES_TRAIN_FILE,
    HUMAN,
    MODEL_INTERPRETATION_FILE,
    PER_DOMAIN_ACCURACY_FILE,
    RESULTS_CSV_FILE,
    RF_TREES,
    ROC_POINTS_FILE,
    SEED,
    TEST_PREDICTIONS_FILE,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAMS,
    ensure_output_dirs,
)

CLFS = ["LR", "SVM", "RF"]


def load_experiment_inputs():
    """Load extracted feature DataFrames and feature-group definitions."""
    tr = pd.read_pickle(FEATURES_TRAIN_FILE)
    te = pd.read_pickle(FEATURES_TEST_FILE)
    groups = json.loads(FEATURE_GROUPS_FILE.read_text(encoding="utf-8"))
    fc1, fc2, fc3 = groups["FC1"], groups["FC2"], groups["FC3"]
    all_dense = fc1 + fc2 + fc3
    configs = {
        "FC1": ("Lexical & stylometric", fc1, False),
        "FC2": ("Sentence length & punctuation", fc2, False),
        "FC3": ("Readability & POS", fc3, False),
        "FC4": ("TF-IDF", [], True),
        "FC5": ("Combined (FC1+FC2+FC3+FC4)", all_dense, True),
    }
    return tr, te, configs, all_dense


def make_clf(name: str):
    """Instantiate one of the three fixed traditional ML classifiers."""
    if name == "LR":
        return LogisticRegression(max_iter=2000, random_state=SEED)
    if name == "SVM":
        return LinearSVC(dual="auto", max_iter=20000, random_state=SEED)
    return RandomForestClassifier(n_estimators=RF_TREES, random_state=SEED, n_jobs=-1)


def make_pipeline(cfg: str, clf_name: str, configs: dict) -> Pipeline:
    """Build the leakage-controlled preprocessing + classifier scikit-learn Pipeline."""
    _, dense_cols, use_tfidf = configs[cfg]
    scale = clf_name in ("LR", "SVM")  # trees are scale-invariant -> no scaling for RF
    parts = []
    if dense_cols:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scale", StandardScaler()))
        parts.append(("dense", Pipeline(steps), dense_cols))
    if use_tfidf:
        parts.append((
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=TFIDF_NGRAMS,
                min_df=TFIDF_MIN_DF,
                max_features=TFIDF_MAX_FEATURES,
                sublinear_tf=True,
            ),
            "text",
        ))
    ct = ColumnTransformer(parts, sparse_threshold=1.0)
    return Pipeline([("features", ct), ("clf", make_clf(clf_name))])


def bootstrap_ci(y, p, rng):
    """Compute 95% percentile bootstrap confidence intervals for accuracy and F1."""
    n = len(y)
    acc, f1 = [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        i = rng.integers(0, n, n)
        acc.append(accuracy_score(y[i], p[i]))
        f1.append(f1_score(y[i], p[i]))
    return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])


def main() -> None:
    """Run all 15 experiments (5 feature configurations x 3 classifiers) and save outputs."""
    ensure_output_dirs()
    tr, te, configs, all_dense = load_experiment_inputs()
    Xtr, ytr = tr[["text"] + all_dense], tr.label_ai.values
    Xte, yte = te[["text"] + all_dense], te.label_ai.values
    rng = np.random.default_rng(SEED)
    rows, preds, rocs, cms, extra = [], {}, {}, {}, {}
    n = 0
    for cfg in configs:
        for clf in CLFS:
            n += 1
            pipe = make_pipeline(cfg, clf, configs)
            t0 = time.time()
            pipe.fit(Xtr, ytr)
            fit_s = time.time() - t0
            pred = pipe.predict(Xte)
            score = pipe.predict_proba(Xte)[:, 1] if clf != "SVM" else pipe.decision_function(Xte)
            acc_ci, f1_ci = bootstrap_ci(yte, pred, rng)
            cm = confusion_matrix(yte, pred, labels=[HUMAN, AI])
            fpr, tpr, _ = roc_curve(yte, score)
            r = dict(
                exp=n,
                config=cfg,
                config_name=configs[cfg][0],
                classifier=clf,
                n_features=pipe.named_steps["features"].transform(Xte.head(2)).shape[1],
                accuracy=accuracy_score(yte, pred),
                precision=precision_score(yte, pred),
                recall=recall_score(yte, pred),
                f1=f1_score(yte, pred),
                roc_auc=roc_auc_score(yte, score),
                acc_ci_low=acc_ci[0],
                acc_ci_high=acc_ci[1],
                f1_ci_low=f1_ci[0],
                f1_ci_high=f1_ci[1],
                tn=cm[0, 0],
                fp=cm[0, 1],
                fn=cm[1, 0],
                tp=cm[1, 1],
                fit_seconds=fit_s,
            )
            rows.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            key = f"{cfg}_{clf}"
            preds[key] = pred
            rocs[key] = (fpr[::max(1, len(fpr) // 400)], tpr[::max(1, len(tpr) // 400)])
            cms[key] = cm.tolist()
            # interpretability extras
            names = pipe.named_steps["features"].get_feature_names_out()
            names = [s.split("__", 1)[1] for s in names]
            m = pipe.named_steps["clf"]
            if clf == "RF":
                extra[key] = {"importance": dict(zip(names, m.feature_importances_.tolist()))}
            elif clf == "LR":
                extra[key] = {"coef": dict(zip(names, m.coef_[0].tolist()))}
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_CSV_FILE, index=False)
    pd.DataFrame(preds).assign(label=yte, domain=te.domain.values).to_csv(TEST_PREDICTIONS_FILE, index=False)
    with open(ROC_POINTS_FILE, "w", encoding="utf-8") as f:
        json.dump({k: [v[0].tolist(), v[1].tolist()] for k, v in rocs.items()}, f)
    with open(CONFUSION_MATRICES_FILE, "w", encoding="utf-8") as f:
        json.dump(cms, f)
    with open(MODEL_INTERPRETATION_FILE, "w", encoding="utf-8") as f:
        json.dump(extra, f)

    # descriptive analysis on TRAINING data only: standardised mean difference per feature
    d = {}
    for c in all_dense:
        a, h = tr.loc[tr.label_ai == AI, c], tr.loc[tr.label_ai == HUMAN, c]
        sp = np.sqrt((a.var() + h.var()) / 2)
        d[c] = dict(mean_ai=a.mean(), mean_human=h.mean(), cohens_d=(a.mean() - h.mean()) / sp if sp else 0.0)
    pd.DataFrame(d).T.to_csv(FEATURE_EFFECT_SIZES_FILE)

    # per-domain accuracy on the test split (same fitted models, no refit)
    pr = pd.read_csv(TEST_PREDICTIONS_FILE)
    out = {k: pr.assign(ok=(pr[k] == pr.label)).groupby("domain").ok.mean() for k in preds}
    pd.DataFrame(out).to_csv(PER_DOMAIN_ACCURACY_FILE)
    print(res[["exp", "config", "classifier", "accuracy", "f1", "roc_auc"]].round(4).to_string())


if __name__ == "__main__":
    main()
