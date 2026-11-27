"""Additional Experiments (X1-X5): XGBoost evaluated across FC1-FC5.

Same data, labels, feature definitions, and preprocessing as the original 15 experiments.
XGBoost is tree-based, so (like Random Forest) no standardisation is applied; median imputation
and TF-IDF are fitted on the training split only. Hyper-parameters are FIXED in advance (below);
nothing is tuned and no early stopping / validation on test data is used.
Pre-declared run order: FC1 and FC5 first, then FC2, FC3, FC4.
"""
import hashlib
import json
import logging
from pathlib import Path
import platform
import re
import sys
import time
import traceback

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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
import xgboost as xgb

from src.config import (
    AI,
    FEATURE_GROUPS_FILE,
    FEATURES_TEST_FILE,
    FEATURES_TRAIN_FILE,
    HUMAN,
    RESULTS_CSV_FILE,
    ROOT,
    SEED,
    TEST_PREDICTIONS_FILE,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAMS,
    XGBOOST_CONFUSION_MATRICES_FILE,
    XGBOOST_LOG_FILE,
    XGBOOST_PREDICTIONS_FILE,
    XGBOOST_RESULTS_CSV_FILE,
    XGBOOST_SENSITIVITY_FILE,
    ensure_output_dirs,
)
from src.evaluation.paired_tests import mcnemar_pair
from src.models.run_experiments import bootstrap_ci, load_experiment_inputs

XGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=1,
    reg_lambda=1.0,
    tree_method="hist",
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=SEED,
    n_jobs=-1,
)

PREDECLARED_ORDER = ["FC1", "FC5", "FC2", "FC3", "FC4"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_logger(logfile: Path) -> logging.Logger:
    lg = logging.getLogger("xgb")
    lg.setLevel(logging.INFO)
    lg.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(logfile, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    lg.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(sh)
    return lg


def _build_xgb_pipeline(dense_cols, use_tfidf: bool) -> Pipeline:
    """Build preprocessing + XGBClassifier pipeline (no feature scaling for tree model)."""
    parts = []
    if dense_cols:
        parts.append(("dense", Pipeline([("impute", SimpleImputer(strategy="median"))]), list(dense_cols)))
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
    return Pipeline([("features", ColumnTransformer(parts, sparse_threshold=1.0)), ("clf", xgb.XGBClassifier(**XGB_PARAMS))])


def _metrics_row(y, pred, score) -> dict:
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


def _p30(t: str) -> str:
    return " ".join(re.sub(r"\s+", " ", t).strip().lower().split()[:30])


def main() -> None:
    """Run the 5 additional XGBoost experiments (FC1, FC5, FC2, FC3, FC4) and save outputs."""
    ensure_output_dirs()
    lg = _make_logger(XGBOOST_LOG_FILE)
    lg.info("python %s | %s", platform.python_version(), platform.platform())
    versions = dict(
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        scikit_learn=sklearn.__version__,
        xgboost=xgb.__version__,
    )
    lg.info("versions: %s", json.dumps(versions))
    for p in (FEATURES_TRAIN_FILE, FEATURES_TEST_FILE, FEATURE_GROUPS_FILE, RESULTS_CSV_FILE, TEST_PREDICTIONS_FILE):
        lg.info("input (read-only) %s sha256=%s", p.relative_to(ROOT), _sha256(p))

    tr, te, configs_dict, all_dense = load_experiment_inputs()
    ytr, yte = tr.label_ai.values, te.label_ai.values
    xgb_configs = [(cfg, configs_dict[cfg][1], configs_dict[cfg][2]) for cfg in PREDECLARED_ORDER]
    lg.info("XGBoost hyper-parameters (fixed in advance, not tuned): %s", XGB_PARAMS)
    lg.info("pre-declared run order: %s", PREDECLARED_ORDER)

    rng = np.random.default_rng(SEED)
    rows, preds, cms, failed, sens = [], {}, {}, [], []
    overlap = te.text.map(_p30).isin(set(tr.text.map(_p30))).values
    ok = ~overlap

    for i, (cfg, dense, use_tfidf) in enumerate(xgb_configs, 1):
        try:
            t0 = time.time()
            pipe = _build_xgb_pipeline(dense, use_tfidf)
            pipe.fit(tr[["text"] + all_dense], ytr)
            X_te = te[["text"] + all_dense]
            nfeat = pipe.named_steps["features"].transform(X_te.head(2)).shape[1]
            pred = pipe.predict(X_te)
            score = pipe.predict_proba(X_te)[:, 1]
            sec = time.time() - t0
            m = _metrics_row(yte, pred, score)
            acc_ci, f1_ci = bootstrap_ci(yte, pred, rng)
            rows.append(dict(
                exp_id=f"X{i}",
                config=cfg,
                n_features=nfeat,
                classifier="XGBoost",
                seed=SEED,
                **m,
                acc_ci_low=acc_ci[0],
                acc_ci_high=acc_ci[1],
                f1_ci_low=f1_ci[0],
                f1_ci_high=f1_ci[1],
                fit_seconds=sec,
            ))
            preds[cfg] = (pred, score)
            cms[f"{cfg}_XGB"] = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
            ms = _metrics_row(yte[ok], pred[ok], score[ok])
            sens.append(dict(
                config=cfg,
                n_test_rows=int(ok.sum()),
                accuracy=ms["accuracy"],
                f1=ms["f1"],
                roc_auc=ms["roc_auc"],
                fpr=ms["fpr"],
            ))
            lg.info(
                "[X%d] %s+XGBoost | features=%d | acc=%.4f P=%.4f R=%.4f F1=%.4f AUC=%.4f FPR=%.4f | %.1fs",
                i, cfg, nfeat, m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"], m["fpr"], sec,
            )
        except Exception:
            failed.append(cfg)
            lg.error("FAILED %s\n%s", cfg, traceback.format_exc())

    res_df = pd.DataFrame(rows)
    orig_pred = pd.read_csv(TEST_PREDICTIONS_FILE)
    assert (orig_pred.label.values == yte).all()
    for clf in ("LR", "SVM", "RF"):
        ps, n10s, n01s = [], [], []
        for cfg in res_df.config:
            pred_df = pd.DataFrame({"xgb": preds[cfg][0], "orig": orig_pred[f"{cfg}_{clf}"].values})
            a, b, p = mcnemar_pair(pred_df, yte, "xgb", "orig")
            n10s.append(a)
            n01s.append(b)
            ps.append(p)
        res_df[f"mcnemar_p_vs_{clf}"] = ps
        res_df[f"xgb_only_correct_vs_{clf}"] = n10s
        res_df[f"{clf}_only_correct"] = n01s

    res_df.to_csv(XGBOOST_RESULTS_CSV_FILE, index=False)
    pred_out = pd.DataFrame({"label": yte, "domain": te.domain.values})
    for cfg, (pr, sc) in preds.items():
        pred_out[f"pred__{cfg}_XGB"] = pr
        pred_out[f"score__{cfg}_XGB"] = sc
    pred_out.to_csv(XGBOOST_PREDICTIONS_FILE, index=False)
    with open(XGBOOST_CONFUSION_MATRICES_FILE, "w", encoding="utf-8") as f:
        json.dump(cms, f)
    pd.DataFrame(sens).to_csv(XGBOOST_SENSITIVITY_FILE, index=False)
    lg.info("FAILED experiments: %s", failed or "none")
    lg.info("DONE")


if __name__ == "__main__":
    main()
