"""Shared helpers for the SUPPLEMENTARY experiments (XGBoost extension and FC5 ablation).

SAFETY: the core project (`data/` and `results/`) is only ever READ. Everything written by the
supplementary experiments goes under `reports/supplementary/`. Helper `safe_write_path` refuses
to hand out any path outside that folder.

The pipeline definition below is a COPY of the logic in `src/models/run_experiments.py`
(median imputation -> optional standardisation -> TF-IDF; classifier last), so the supplementary
experiments use exactly the same data, labels, feature definitions and preprocessing.
"""
import hashlib
import json
import logging
from pathlib import Path
import platform
import re
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ADD_ROOT = Path(__file__).resolve().parents[1]          # .../reports/supplementary
REPO_ROOT = ADD_ROOT.parents[1]                         # repository root (READ ONLY for core inputs)

ORIG_DATA = REPO_ROOT / "data"
ORIG_PROCESSED = ORIG_DATA / "processed"
ORIG_METADATA = ORIG_DATA / "metadata"
ORIG_RESULTS = REPO_ROOT / "results"
ORIG_RESULTS_CSV = ORIG_RESULTS / "experiment_metrics" / "results_15_experiments.csv"
ORIG_TEST_PREDS = ORIG_RESULTS / "predictions" / "test_predictions.csv"

XGB_RESULTS_CSV = ORIG_RESULTS / "experiment_metrics" / "results_xgboost_experiments.csv"
XGB_PREDS_CSV = ORIG_RESULTS / "predictions" / "test_predictions_xgboost.csv"
XGB_SENS_CSV = ORIG_RESULTS / "experiment_metrics" / "xgboost_sensitivity_excluding_prefix_overlap.csv"
XGB_FIG_PNG = ORIG_RESULTS / "figures" / "fig_xgboost_classifier_comparison.png"
ABL_DIR = ADD_ROOT / "results" / "feature_ablation"
TABLES_DIR = ADD_ROOT / "tables"
SUPP_FIG_DIR = ADD_ROOT / "figures"
SUPP_DOCS_DIR = ADD_ROOT / "docs"

SEED = 42
EXTRA_SEEDS = [43, 44, 45, 46]
TFIDF_MAX_FEATURES, TFIDF_NGRAMS, TFIDF_MIN_DF = 10000, (1, 2), 5   # identical to src/config.py
RF_TREES = 200                                                       # identical to src/config.py
BOOTSTRAP_RESAMPLES = 1000
HUMAN, AI = 0, 1


def safe_write_path(*parts):
    """Resolve an output path strictly inside reports/supplementary/."""
    p = ADD_ROOT.joinpath(*parts).resolve()
    assert str(p).startswith(str(ADD_ROOT.resolve())), f"refusing to write outside supplementary: {p}"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def sha256(path):
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_logger(name, logfile):
    """Create a dual file + stdout logger."""
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(logfile, mode="w")
    fh.setFormatter(fmt)
    lg.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(sh)
    return lg


def log_environment(lg, extra_versions=None):
    """Log Python/package versions and SHA-256 hashes of read-only core project inputs."""
    lg.info("python %s | %s", platform.python_version(), platform.platform())
    v = dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__)
    v.update(extra_versions or {})
    lg.info("versions: %s", json.dumps(v))
    for p in (
        ORIG_PROCESSED / "features_train.pkl",
        ORIG_PROCESSED / "features_test.pkl",
        ORIG_METADATA / "feature_groups.json",
        ORIG_RESULTS_CSV,
        ORIG_TEST_PREDS,
    ):
        lg.info("input (read-only) %s sha256=%s", p.relative_to(REPO_ROOT), sha256(p))


def load_data():
    """Load core project feature pickles and feature group metadata (read-only)."""
    tr = pd.read_pickle(ORIG_PROCESSED / "features_train.pkl")
    te = pd.read_pickle(ORIG_PROCESSED / "features_test.pkl")
    groups = json.loads((ORIG_METADATA / "feature_groups.json").read_text(encoding="utf-8"))
    return tr, te, groups


def build_pipeline(dense_cols, use_tfidf, clf, scale):
    """Copy of the original pipeline logic. `scale` is False for tree models (RF / XGBoost)."""
    parts = []
    if dense_cols:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scale", StandardScaler()))
        parts.append(("dense", Pipeline(steps), list(dense_cols)))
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
    return Pipeline([("features", ColumnTransformer(parts, sparse_threshold=1.0)), ("clf", clf)])


def metrics_row(y, pred, score):
    """Compute classification metrics and confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[HUMAN, AI]).ravel()
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred),
        recall=recall_score(y, pred),
        f1=f1_score(y, pred),
        roc_auc=roc_auc_score(y, score),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
        fpr=fp / (fp + tn),
        fnr=fn / (fn + tp),
    )


def bootstrap_ci(y, pred, rng):
    """Compute 95% percentile bootstrap confidence intervals for accuracy and F1."""
    n = len(y)
    acc, f1 = [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        i = rng.integers(0, n, n)
        acc.append(accuracy_score(y[i], pred[i]))
        f1.append(f1_score(y[i], pred[i]))
    return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])


def mcnemar_exact(y, pred_a, pred_b):
    """Compute exact two-sided McNemar test counts and p-value."""
    from scipy.stats import binomtest

    ca, cb = pred_a == y, pred_b == y
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return n10, n01, (binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)


def _p30(t):
    return " ".join(re.sub(r"\s+", " ", t).strip().lower().split()[:30])


def prefix_overlap_mask(tr, te):
    """True for test rows whose first 30 words also start a TRAIN-sample text (shared-source-prompt overlap,
    documented in the original audit). Used ONLY for a sensitivity analysis; the split itself is unchanged."""
    return te.text.map(_p30).isin(set(tr.text.map(_p30))).values
