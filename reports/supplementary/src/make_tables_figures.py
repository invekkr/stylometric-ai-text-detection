"""Build Tables A-D and the three required figures from the saved result files only.
Figures are drawn only for experiments that have a row in the saved results files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from supporting_scripts import *

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
NAVY, TEAL, ORANGE, GREY, PURPLE = "#1f3b5c", "#2a9d8f", "#e76f51", "#6c757d", "#8a5cf6"
CFG_NAME = {"FC1": "FC1\nLexical &\nstylometric", "FC2": "FC2\nSentence &\npunctuation", "FC3": "FC3\nReadability\n& POS",
            "FC4": "FC4\nTF-IDF", "FC5": "FC5\nCombined"}
ORDER = ["FC1", "FC2", "FC3", "FC4", "FC5"]
CLF = {"LR": "Logistic Regression", "SVM": "Linear SVM", "RF": "Random Forest"}


def md(df, path):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    path.write_text("\n".join(lines) + "\n")


def save_table(df, name):
    df.to_csv(safe_write_path("tables", name + ".csv"), index=False); md(df, safe_write_path("tables", name + ".md"))


f4 = lambda x: f"{x:.4f}"
pc = lambda x: f"{100 * x:.2f}"
sg = lambda x: f"{100 * x:+.2f}"
pv = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"

O = pd.read_csv(ORIG_RESULTS_CSV)      # ORIGINAL results, read only
O["fpr"] = O.fp / (O.fp + O.tn)
X = pd.read_csv(XGB_RESULTS_CSV)
A = pd.read_csv(ABL_DIR / "results.csv")
S = pd.read_csv(ABL_DIR / "results_multiseed_summary.csv")

# ---- Table A: ORIGINAL results (unchanged values)
TA = pd.DataFrame({"Exp.": O.exp, "Feature configuration": O.config_name, "Config": O.config, "Classifier": O.classifier.map(CLF),
                   "Accuracy (%)": O.accuracy.map(pc), "Precision (%)": O.precision.map(pc), "Recall (%)": O.recall.map(pc),
                   "F1 (%)": O.f1.map(pc), "ROC-AUC (%)": O.roc_auc.map(pc), "FPR (%)": O.fpr.map(pc), "Source": "ORIGINAL study"})
save_table(TA, "Table_A_original_15_experiments")

# ---- Table B: XGBoost vs original classifiers, same split / features / preprocessing
rows = []
for cfg in X.config:
    for clf in ("LR", "SVM", "RF"):
        r = O[(O.config == cfg) & (O.classifier == clf)].iloc[0]
        rows.append([cfg, CLF[clf], pc(r.accuracy), pc(r.precision), pc(r.recall), pc(r.f1), pc(r.roc_auc), pc(r.fpr), "original"])
    x = X[X.config == cfg].iloc[0]
    rows.append([cfg, "XGBoost", pc(x.accuracy), pc(x.precision), pc(x.recall), pc(x.f1), pc(x.roc_auc), pc(x.fpr), "ADDITIONAL"])
TB = pd.DataFrame(rows, columns=["Config", "Classifier", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)", "ROC-AUC (%)", "FPR (%)", "Source"])
TB["_o"] = TB.Config.map({c: i for i, c in enumerate(ORDER)}); TB = TB.sort_values("_o", kind="stable").drop(columns="_o")
save_table(TB, "Table_B_xgboost_vs_original_classifiers")
rows = []
for _, x in X.iterrows():
    o_rf = O[(O.config == x.config) & (O.classifier == "RF")].iloc[0]
    rows.append([x.config, pc(x.accuracy), pc(o_rf.accuracy), sg(x.accuracy - o_rf.accuracy), sg(x.f1 - o_rf.f1), sg(x.roc_auc - o_rf.roc_auc),
                 pv(x.mcnemar_p_vs_RF), pv(x.mcnemar_p_vs_LR), pv(x.mcnemar_p_vs_SVM)])
TB2 = pd.DataFrame(rows, columns=["Config", "XGBoost acc (%)", "Random Forest acc (%)", "Δ acc XGB−RF (pts)", "Δ F1 XGB−RF (pts)", "Δ AUC XGB−RF (pts)",
                                  "McNemar p vs RF", "McNemar p vs LR", "McNemar p vs SVM"])
save_table(TB2, "Table_B2_xgboost_minus_random_forest")

# ---- Table C: ablation
TC = pd.DataFrame({"Feature configuration": A.config, "Features": A.n_features, "Accuracy (%)": A.accuracy.map(pc),
                   "Accuracy 95% CI": [f"{pc(l)}–{pc(h)}" for l, h in zip(A.acc_ci_low, A.acc_ci_high)],
                   "Precision (%)": A.precision.map(pc), "Recall (%)": A.recall.map(pc), "F1 (%)": A.f1.map(pc), "ROC-AUC (%)": A.roc_auc.map(pc),
                   "FPR (%)": A.fpr.map(pc), "Δ acc vs FC5 (pts)": A.delta_accuracy_vs_baseline.map(sg), "Δ F1 vs FC5 (pts)": A.delta_f1_vs_baseline.map(sg),
                   "McNemar p vs FC5": [("—" if i == 0 else pv(p)) for i, p in enumerate(A.mcnemar_p_vs_baseline)]})
save_table(TC, "Table_C_feature_ablation")
TC2 = pd.DataFrame({"Feature configuration": S.config, "Features": S.n_features, "Seeds": S.n_seeds,
                    "Accuracy mean ± sd (%)": [f"{pc(m)} ± {100 * s:.2f}" for m, s in zip(S.acc_mean, S.acc_std)],
                    "F1 mean ± sd (%)": [f"{pc(m)} ± {100 * s:.2f}" for m, s in zip(S.f1_mean, S.f1_std)],
                    "ROC-AUC mean ± sd (%)": [f"{pc(m)} ± {100 * s:.2f}" for m, s in zip(S.auc_mean, S.auc_std)],
                    "Δ mean acc vs FC5 (pts)": S.delta_acc_mean_vs_baseline.map(sg), "Δ mean F1 vs FC5 (pts)": S.delta_f1_mean_vs_baseline.map(sg)})
save_table(TC2, "Table_C2_feature_ablation_five_seeds")

# ---- Table D: sensitivity analysis excluding test rows that share a source-prompt prefix with a training text
sa = pd.read_csv(ABL_DIR / "sensitivity_excluding_prefix_overlap.csv")
sx = pd.read_csv(XGB_SENS_CSV)
rows = []
for _, r in A.iterrows():
    s = sa[sa.config == r.config].iloc[0]; rows.append([r.config, "Random Forest", pc(r.accuracy), pc(s.accuracy), sg(s.accuracy - r.accuracy), pc(r.f1), pc(s.f1)])
for _, r in X.iterrows():
    s = sx[sx.config == r.config].iloc[0]; rows.append([f"{r.config} + XGBoost", "XGBoost", pc(r.accuracy), pc(s.accuracy), sg(s.accuracy - r.accuracy), pc(r.f1), pc(s.f1)])
TD = pd.DataFrame(rows, columns=["Experiment", "Classifier", "Acc, all 4000 (%)", "Acc, 3882 rows (%)", "Change (pts)", "F1, all 4000 (%)", "F1, 3882 rows (%)"])
save_table(TD, "Table_D_sensitivity_excluding_prefix_overlap")

# ---- Figure 1: classifier performance comparison (original + XGBoost where it ran)
fig, ax = plt.subplots(figsize=(10, 4.4)); x = np.arange(len(ORDER)); w = 0.2
cols = {"LR": NAVY, "SVM": TEAL, "RF": ORANGE, "XGB": PURPLE}
names = {**CLF, "XGB": "XGBoost (additional)"}
for i, k in enumerate(["LR", "SVM", "RF", "XGB"]):
    vals = []
    for cfg in ORDER:
        if k == "XGB":
            r = X[X.config == cfg]; vals.append(r.accuracy.iloc[0] if len(r) else np.nan)
        else:
            vals.append(O[(O.config == cfg) & (O.classifier == k)].accuracy.iloc[0])
    b = ax.bar(x + (i - 1.5) * w, vals, w, color=cols[k], label=names[k], hatch="//" if k == "XGB" else None, edgecolor="white")
    for xi, v in zip(x + (i - 1.5) * w, vals):
        if not np.isnan(v): ax.text(xi, v + 0.004, f"{100 * v:.1f}", ha="center", fontsize=6.5, rotation=90, va="bottom")
ax.axhline(0.5, color=GREY, ls="--", lw=0.8); ax.set_ylim(0.5, 0.95); ax.set_xticks(x); ax.set_xticklabels([CFG_NAME[c] for c in ORDER], fontsize=8)
ax.set_ylabel("Test accuracy"); ax.set_title("Classifier performance comparison on the same test split (original classifiers and additional XGBoost)", fontsize=10)
ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8); fig.tight_layout(); fig.savefig(XGB_FIG_PNG); plt.close(fig)

# ---- Figures 2 and 3: ablation accuracy / F1
short = {"FC5 (all groups, baseline)": "FC5\n(baseline)", "FC5 without FC1": "FC5\nwithout FC1", "FC5 without FC2": "FC5\nwithout FC2",
         "FC5 without FC3": "FC5\nwithout FC3", "FC5 without FC4": "FC5\nwithout FC4\n(63 features)"}
for metric, ci, ylabel, fname, title, seedcol in (("accuracy", ("acc_ci_low", "acc_ci_high"), "Test accuracy", "Figure_2_ablation_accuracy.png",
                                                 "Feature ablation: accuracy of FC5 with one feature group removed (Random Forest)", "acc_mean"),
                                                ("f1", ("f1_ci_low", "f1_ci_high"), "Test F1-score", "Figure_3_ablation_f1.png",
                                                 "Feature ablation: F1-score of FC5 with one feature group removed (Random Forest)", "f1_mean")):
    fig, ax = plt.subplots(figsize=(8.2, 4.2)); xs = np.arange(len(A)); v = A[metric].values
    colors = [NAVY] + [ORANGE if d < -0.02 else TEAL for d in (v[1:] - v[0])]
    ax.bar(xs, v, 0.58, color=colors, yerr=[v - A[ci[0]].values, A[ci[1]].values - v], capsize=3, error_kw=dict(lw=0.9))
    ax.axhline(v[0], color=GREY, ls="--", lw=0.9, label="FC5 baseline (seed 42)")
    ax.scatter(xs, S[seedcol].values, marker="D", color="black", s=22, zorder=5, label="mean of 5 seeds")
    for xi, vi, d in zip(xs, v, v - v[0]):
        ax.text(xi, A[ci[1]].values[xi] + 0.004, f"{100 * vi:.2f}" + ("" if xi == 0 else f"\n({100 * d:+.2f})"), ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([short[c] for c in A.config], fontsize=8); ax.set_ylim(0.70, 0.95)
    ax.set_ylabel(ylabel + " (bars: 95% bootstrap CI)"); ax.set_title(title, fontsize=9.5); ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout(); fig.savefig(safe_write_path("figures", fname)); plt.close(fig)
print("tables and figures written")
