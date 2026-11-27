"""Independent check: recompute every metric in the additional-experiment result tables from the SAVED prediction
files and compare with the values stored in results.csv. Also checks consistency with the original project files
(read-only) and that the original FC5+RF baseline is reproduced."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from supporting_scripts import *

out = []
def say(s):
    print(s); out.append(s)

orig_res = pd.read_csv(ORIG_RESULTS_CSV); orig_pred = pd.read_csv(ORIG_TEST_PREDS)
best = orig_res.sort_values("accuracy").iloc[-1]
say(f"[original, read-only] best existing experiment: {best.config}+{best.classifier}: acc={best.accuracy:.4f} P={best.precision:.4f} "
    f"R={best.recall:.4f} F1={best.f1:.4f} AUC={best.roc_auc:.4f}   (task brief: 83.95 / 88.93 / 77.55 / 82.85 / 90.82)")
chk = (round(best.accuracy, 4), round(best.precision, 4), round(best.recall, 4), round(best.f1, 4), round(best.roc_auc, 4))
say(f"[original] matches brief: {chk == (0.8395, 0.8893, 0.7755, 0.8285, 0.9082)}  | n experiments in original file: {len(orig_res)}")

def check(res_csv, pred_csv, name_fn, label):
    R = pd.read_csv(res_csv); P = pd.read_csv(pred_csv)
    assert (P.label.values == orig_pred.label.values).all(), "test labels differ from original test split!"
    say(f"\n[{label}] {len(R)} result rows; prediction file rows={len(P)}; labels identical to original test split: True")
    worst = 0
    for _, r in R.iterrows():
        key = name_fn(r); y = P.label.values; pred = P[f"pred__{key}"].values; sc = P[f"score__{key}"].values
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        diffs = [abs(accuracy_score(y, pred) - r.accuracy), abs(precision_score(y, pred) - r.precision), abs(recall_score(y, pred) - r.recall),
                 abs(f1_score(y, pred) - r.f1), abs(roc_auc_score(y, sc) - r.roc_auc), abs(fp / (fp + tn) - r.fpr),
                 abs(tn - r.tn) + abs(fp - r.fp) + abs(fn - r.fn) + abs(tp - r.tp)]
        worst = max(worst, max(diffs))
        say(f"   {key:32s} acc={accuracy_score(y, pred):.4f} F1={f1_score(y, pred):.4f} AUC={roc_auc_score(y, sc):.4f} CM=[{tn},{fp},{fn},{tp}]  max|diff vs results.csv|={max(diffs):.1e}")
    say(f"   -> maximum difference between recomputed and stored metrics: {worst:.2e}  ({'PASS' if worst < 1e-9 else 'FAIL'})")
    return R, P

Ra, Pa = check(ABL_DIR / "results.csv", ABL_DIR / "predictions.csv", lambda r: r.config, "ablation")
base_same = bool((Pa[f"pred__{Ra.config.iloc[0]}"].values == orig_pred["FC5_RF"].values).all())
say(f"[ablation] baseline predictions identical to ORIGINAL FC5_RF predictions (4000/4000 texts): {base_same}")
say("[ablation] feature counts: " + ", ".join(f"{c}: {n}" for c, n in zip(Ra.config, Ra.n_features)))
exp_counts = {"FC5 (all groups, baseline)": 10063, "FC5 without FC1": 10063 - 14, "FC5 without FC2": 10063 - 22, "FC5 without FC3": 10063 - 27, "FC5 without FC4": 63}
say("[ablation] expected counts (10063 minus removed block; w/o FC4 = 63): " + ("MATCH" if all(exp_counts[c] == n for c, n in zip(Ra.config, Ra.n_features)) else "MISMATCH"))
Rx, Px = check(XGB_RESULTS_CSV, XGB_PREDS_CSV, lambda r: f"{r.config}_XGB", "xgboost")
say("\n[xgboost] configurations that ran: " + ", ".join(Rx.config))
open(SUPP_DOCS_DIR / "verification_output.txt", "w").write("\n".join(out) + "\n")
