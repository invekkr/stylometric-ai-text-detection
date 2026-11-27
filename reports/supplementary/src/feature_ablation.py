"""ADDITIONAL EXPERIMENT 2 - feature-group ablation on FC5 with Random Forest (200 trees).

FC5 = FC1 (14) + FC2 (22) + FC3 (27) interpretable features  +  FC4 TF-IDF (10,000 terms).
Each ablation removes exactly one of those four blocks and keeps everything else unchanged.
Same train/test split, same preprocessing (median imputation; TF-IDF fitted on train only),
same Random Forest settings as the original project, seed 42 (primary) + 4 extra seeds (variance check).
"""
import time, traceback
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from supporting_scripts import *

lg = make_logger("ablation", safe_write_path("results", "feature_ablation", "execution_log.txt"))
log_environment(lg)
tr, te, G = load_data()
ytr, yte = tr.label_ai.values, te.label_ai.values
lg.info("train n=%d (AI %d) | test n=%d (AI %d)", len(tr), ytr.sum(), len(te), yte.sum())
FC1, FC2, FC3 = G["FC1"], G["FC2"], G["FC3"]
lg.info("feature counts: FC1=%d FC2=%d FC3=%d  (sum=%d), FC4 TF-IDF max_features=%d", len(FC1), len(FC2), len(FC3),
        len(FC1) + len(FC2) + len(FC3), TFIDF_MAX_FEATURES)
assert not (set(FC1) & set(FC2) | set(FC1) & set(FC3) | set(FC2) & set(FC3)), "groups overlap"

CONFIGS = [  # name, dense columns kept, TF-IDF kept, removed block
    ("FC5 (all groups, baseline)", FC1 + FC2 + FC3, True, "none"),
    ("FC5 without FC1", FC2 + FC3, True, "FC1"),
    ("FC5 without FC2", FC1 + FC3, True, "FC2"),
    ("FC5 without FC3", FC1 + FC2, True, "FC3"),
    ("FC5 without FC4", FC1 + FC2 + FC3, False, "FC4"),
]
rf = lambda seed: RandomForestClassifier(n_estimators=RF_TREES, random_state=seed, n_jobs=-1)
lg.info("Random Forest: n_estimators=%d, criterion=gini, max_features=sqrt, max_depth=None, random_state=%d (primary)", RF_TREES, SEED)

rng = np.random.default_rng(SEED)
rows, preds, multi, failed = [], {}, [], []
overlap = prefix_overlap_mask(tr, te)
lg.info("sensitivity mask: %d test rows share a 30-word prefix with a train-sample text", overlap.sum())
sens = []
for i, (name, dense, tfidf, removed) in enumerate(CONFIGS, 1):
    try:
        for seed in [SEED] + EXTRA_SEEDS:
            t0 = time.time()
            pipe = build_pipeline(dense, tfidf, rf(seed), scale=False)
            pipe.fit(tr[["text"] + dense], ytr)
            nfeat = pipe.named_steps["features"].transform(te[["text"] + dense].head(2)).shape[1]
            pred = pipe.predict(te[["text"] + dense]); score = pipe.predict_proba(te[["text"] + dense])[:, 1]
            m = metrics_row(yte, pred, score); sec = time.time() - t0
            multi.append(dict(config=name, seed=seed, n_features=nfeat, **{k: m[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "fpr")}))
            if seed == SEED:
                acc_ci, f1_ci = bootstrap_ci(yte, pred, rng)
                rows.append(dict(exp_id=f"A{i}", config=name, removed_group=removed, n_features=nfeat, classifier="Random Forest (200 trees)",
                                 seed=seed, **m, acc_ci_low=acc_ci[0], acc_ci_high=acc_ci[1], f1_ci_low=f1_ci[0], f1_ci_high=f1_ci[1], fit_seconds=sec))
                preds[name] = (pred, score)
                ok = ~overlap
                ms = metrics_row(yte[ok], pred[ok], score[ok])
                sens.append(dict(config=name, n_test_rows=int(ok.sum()), accuracy=ms["accuracy"], f1=ms["f1"], roc_auc=ms["roc_auc"], fpr=ms["fpr"]))
                lg.info("[A%d] %s | features=%d | acc=%.4f P=%.4f R=%.4f F1=%.4f AUC=%.4f FPR=%.4f | fit+predict %.1fs",
                        i, name, nfeat, m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"], m["fpr"], sec)
            else:
                lg.info("      seed %d: acc=%.4f F1=%.4f", seed, m["accuracy"], m["f1"])
    except Exception:
        failed.append(name); lg.error("FAILED %s\n%s", name, traceback.format_exc())

R = pd.DataFrame(rows)
base = R.iloc[0]
R["delta_accuracy_vs_baseline"] = R.accuracy - base.accuracy
R["delta_f1_vs_baseline"] = R.f1 - base.f1
R["delta_roc_auc_vs_baseline"] = R.roc_auc - base.roc_auc
mc = []
for name in R.config:
    n10, n01, p = mcnemar_exact(yte, preds[name][0], preds[CONFIGS[0][0]][0]) if name != CONFIGS[0][0] else (0, 0, 1.0)
    mc.append((n10, n01, p))
R["mcnemar_ablated_only_correct"] = [m[0] for m in mc]; R["mcnemar_baseline_only_correct"] = [m[1] for m in mc]; R["mcnemar_p_vs_baseline"] = [m[2] for m in mc]
R.to_csv(safe_write_path("results", "feature_ablation", "results.csv"), index=False)
P = pd.DataFrame({"label": yte, "domain": te.domain.values})
for name, (pr, sc) in preds.items():
    P[f"pred__{name}"] = pr; P[f"score__{name}"] = sc
P.to_csv(safe_write_path("results", "feature_ablation", "predictions.csv"), index=False)
M = pd.DataFrame(multi); M.to_csv(safe_write_path("results", "feature_ablation", "results_multiseed_all_runs.csv"), index=False)
S = M.groupby("config", sort=False).agg(n_seeds=("seed", "count"), n_features=("n_features", "first"),
        acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"), f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std")).reset_index()
bm = S.iloc[0]; S["delta_acc_mean_vs_baseline"] = S.acc_mean - bm.acc_mean; S["delta_f1_mean_vs_baseline"] = S.f1_mean - bm.f1_mean
S.to_csv(safe_write_path("results", "feature_ablation", "results_multiseed_summary.csv"), index=False)
pd.DataFrame(sens).to_csv(safe_write_path("results", "feature_ablation", "sensitivity_excluding_prefix_overlap.csv"), index=False)

# reproducibility check: baseline of the ablation must equal the ORIGINAL FC5+RF experiment
orig = pd.read_csv(ORIG_TEST_PREDS)
assert (orig.label.values == yte).all()
same = bool((orig["FC5_RF"].values == preds[CONFIGS[0][0]][0]).all())
lg.info("baseline predictions identical to ORIGINAL FC5_RF predictions: %s", same)
lg.info("FAILED experiments: %s", failed or "none")
lg.info("DONE. wrote results.csv, predictions.csv, multiseed files, sensitivity file")
