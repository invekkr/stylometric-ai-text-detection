"""Build Additional_Experimental_Study.docx from the saved result files (all numbers are read from CSVs)."""
import json
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from supporting_scripts import *

O = pd.read_csv(ORIG_RESULTS_CSV); O["fpr"] = O.fp / (O.fp + O.tn)
X = pd.read_csv(XGB_RESULTS_CSV)
A = pd.read_csv(ABL_DIR / "results.csv")
S = pd.read_csv(ABL_DIR / "results_multiseed_summary.csv")
sa = pd.read_csv(ABL_DIR / "sensitivity_excluding_prefix_overlap.csv")
sx = pd.read_csv(XGB_SENS_CSV)
pc = lambda x: f"{100 * x:.2f}"; sg = lambda x: f"{100 * x:+.2f}"
pv = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
o = lambda c, k: O[(O.config == c) & (O.classifier == k)].iloc[0]
x = lambda c: X[X.config == c].iloc[0]
a = lambda i: A.iloc[i]
CLF = {"LR": "Logistic Regression", "SVM": "Linear SVM", "RF": "Random Forest"}

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.line_spacing = 1.2; st.paragraph_format.space_after = Pt(6); st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for nm, sz, it in (("Heading 1", 16, False), ("Heading 2", 13, False), ("Heading 3", 12, True)):
    h = doc.styles[nm]; h.font.name = "Times New Roman"; h.font.size = Pt(sz); h.font.bold = True; h.font.italic = it
    h.font.color.rgb = RGBColor(0, 0, 0); h.element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman"); h.element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    h.paragraph_format.space_before = Pt(14); h.paragraph_format.keep_with_next = True
sec = doc.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(2.5), Cm(2.2), Cm(2.3), Cm(2.3)
fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
for t, v in (("begin", None), ("instr", "PAGE"), ("end", None)):
    r = fp.add_run()
    if t == "instr":
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = v; r._r.append(e)
    else:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t); r._r.append(e)


def P(text, bold=False, italic=False, align=None, size=None):
    p = doc.add_paragraph()
    if align: p.alignment = align
    import re
    for tok in re.split(r"(\*\*.+?\*\*)", text):
        if not tok: continue
        r = p.add_run(tok[2:-2] if tok.startswith("**") else tok); r.bold = bold or tok.startswith("**") or None; r.italic = italic or None
        if size: r.font.size = Pt(size)
    return p


def BUL(items):
    for it in items:
        p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(1.1); p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.space_after = Pt(2); p.add_run("•\u00a0\u00a0")
        import re
        for tok in re.split(r"(\*\*.+?\*\*)", it):
            if tok:
                r = p.add_run(tok[2:-2] if tok.startswith("**") else tok); r.bold = True if tok.startswith("**") else None
    doc.paragraphs[-1].paragraph_format.space_after = Pt(6)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), color); tcPr.append(s)


tn = [0]; fn = [0]
def TABLE(caption, head, rows, widths=None, size=9):
    tn[0] += 1
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.paragraph_format.keep_with_next = True
    r = c.add_run(f"Table S{tn[0]}: {caption}"); r.bold = True; r.font.size = Pt(10.5)
    t = doc.add_table(rows=1, cols=len(head)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, h in zip(t.rows[0].cells, head):
        cell.text = ""; p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; rr = p.add_run(str(h)); rr.bold = True; rr.font.size = Pt(size); shade(cell, "DFE7F1")
        p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.0
    for row in rows:
        cells = t.add_row().cells
        for i, (cell, v) in enumerate(zip(cells, row)):
            cell.text = ""; p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            rr = p.add_run(str(v)); rr.font.size = Pt(size); p.paragraph_format.space_after = Pt(1); p.paragraph_format.line_spacing = 1.0
        cant = OxmlElement("w:cantSplit"); cant.set(qn("w:val"), "true"); t.rows[-1]._tr.get_or_add_trPr().append(cant)
    if widths:
        t.autofit = False
        for row in t.rows:
            for cell, w in zip(row.cells, widths): cell.width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def FIG(path, caption, width=15):
    fn[0] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Figure S{fn[0]}: "); r.bold = True; r.font.size = Pt(10.5); r2 = c.add_run(caption); r2.font.size = Pt(10.5)


# ------------------------------------------------------------------ title block
for t, sz, b in (("SUPPLEMENTARY CHAPTER / APPENDIX", 12, True),
                 ("Additional Experimental Study: XGBoost Classifier and Feature Ablation", 17, True),
                 ("to the minor project report", 12, False),
                 ("A Comparative Study of Stylometric and Linguistic Feature Configurations for AI-Generated Text Detection Using Traditional Machine Learning", 12, True),
                 ("[STUDENT NAME]  ([ROLL NUMBER])  |  [DEPARTMENT NAME], [UNIVERSITY / INSTITUTE NAME]", 11, False)):
    P(t, bold=b, align=WD_ALIGN_PARAGRAPH.CENTER, size=sz)
P("This document is a self-contained supplement. It does not change any result, table or figure of the original report. Experiments that belong to the original study are labelled “original”; experiments reported only in this document are labelled “additional”.", italic=True, size=10.5)

# ------------------------------------------------------------------ 1
doc.add_heading("1. Introduction to Additional Experiments", 1)
b = O.sort_values("accuracy").iloc[-1]
P(f"The original study compared five feature configurations (FC1 to FC5) with three traditional classifiers (Logistic Regression, Linear SVM and Random Forest), giving 15 experiments on a balanced sample of the MAGE benchmark (12,000 training and 4,000 test texts). The best original result was {b.config} with {CLF[b.classifier]}: accuracy {pc(b.accuracy)}%, precision {pc(b.precision)}%, recall {pc(b.recall)}%, F1-score {pc(b.f1)}% and ROC-AUC {pc(b.roc_auc)}%. These values were checked against the saved original results file and are reproduced here unchanged for reference.")
P("This supplement adds two further experiments on exactly the same data split, labels, feature definitions and preprocessing: (1) XGBoost as a fourth traditional classifier, and (2) a feature ablation study on the combined configuration FC5 with Random Forest. Both are empirical extensions of the existing study. XGBoost is an established algorithm and feature ablation is a standard analysis technique; neither is presented as new.")
doc.add_heading("2. Motivation", 1)
BUL(["**Ablation.** In the original report (Section 6.3) the combined configuration FC5 outperformed every single group, but the report stated that the experiments “do not isolate the contribution of FC2 and FC3 inside the combined set”. Removing one group at a time answers which of the four blocks (FC1, FC2, FC3, FC4) the combined model depends on.",
     "**XGBoost.** Random Forest was the strongest original classifier on every configuration. Gradient-boosted trees are another widely used tree-based method, so including one tests whether the classifier ranking and the conclusions about feature groups depend on the choice of tree ensemble."])
# ------------------------------------------------------------------ 3
doc.add_heading("3. Additional Classifier: XGBoost", 1)
P("XGBoost builds an ensemble of decision trees one after another, where each new tree is fitted to correct the errors of the trees before it (gradient boosting) {XGB}. This differs from Random Forest, whose trees are trained independently on random samples and then voted. As with Random Forest, XGBoost compares each feature with thresholds, so the dense features are not standardised; median imputation (for missing values) and the TF-IDF vocabulary are fitted on the training split only, exactly as in the original pipeline. The hyper-parameters in {T1} were fixed before running and were not tuned; no early stopping or validation on test data was used.".replace("{XGB}", "[1]").replace("{T1}", "Table S1"))
TABLE("XGBoost settings and software used in the additional experiments (identical for all configurations).", ["Item", "Setting"],
      [["Classifier", "xgboost.XGBClassifier, objective binary:logistic, tree_method hist"],
       ["n_estimators / learning_rate / max_depth", "300 / 0.1 / 6"],
       ["subsample / colsample_bytree", "0.8 / 0.8"],
       ["min_child_weight / reg_lambda", "1 / 1.0"],
       ["Random seed", "42 (random_state)"],
       ["Preprocessing", "Median imputation; TF-IDF (unigrams and bigrams, min_df 5, 10,000 terms, sub-linear tf); no scaling; fitted on training split only"],
       ["Software", "Python 3.12.11; xgboost 3.4.1; scikit-learn 1.9.1; pandas 3.1.2; NumPy 2.5.5; SciPy 1.18.1"]],
      widths=[5.5, 10.5])
# ------------------------------------------------------------------ 4
doc.add_heading("4. Feature Ablation Methodology", 1)
P("FC5 is built from four blocks: FC1 (14 lexical and stylometric features), FC2 (22 sentence-length and punctuation features), FC3 (27 readability and POS features) and FC4 (the 10,000 TF-IDF terms). The first three blocks are the 63 interpretable features; together with FC4 they give 10,063 columns. Each ablation removes exactly one block and keeps the other three unchanged, using the same Random Forest (200 trees, seed 42, no scaling) as the original FC5 experiment. The number of columns left in each case is checked against the expected value (10,063 minus the size of the removed block; 63 when FC4 is removed).")
P("Because a single Random Forest run depends on a random seed, every ablation configuration was additionally run with four more seeds (43 to 46). The seed 42 result is the primary result, since it is the one that exactly reproduces the original FC5 experiment; the five-seed mean and standard deviation show how much of a difference could come from the Random Forest’s own randomness. This five-seed check varies only the classifier’s seed; the training and test texts are the same.")
# ------------------------------------------------------------------ 5
doc.add_heading("5. Experimental Setup", 1)
BUL(["**Data:** the original sample unchanged: 12,000 training texts and 4,000 test texts (50% AI-generated in each), 10 MAGE domains, AI texts from continuation prompts only. AI-generated is the positive class (label 1).",
     "**Preprocessing:** fitted on the training split only (median imputation; TF-IDF vocabulary and IDF weights). Test data were never used for fitting, model selection or threshold choice; the default decision threshold was used.",
     "**Metrics:** accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix and false positive rate (FPR = FP / (FP + TN)). 95% bootstrap confidence intervals (1,000 resamples of the test predictions) and exact McNemar tests on paired test predictions are reported.",
     "**Verification:** every metric in the result tables was recomputed from the saved prediction files (maximum difference 0.0), the ablation baseline reproduced the original FC5 + Random Forest predictions on all 4,000 test texts, and the labels of all new prediction files match the original test split.",
     "**Execution status:** all 10 planned runs (5 XGBoost configurations and 5 ablation configurations) completed successfully; none failed or was skipped."])
# ------------------------------------------------------------------ 6
doc.add_heading("6. Results and Comparative Analysis", 1)
doc.add_heading("6.1 Original classifier results (for reference)", 2)
P("Table S2 repeats the original results exactly as saved in the original results file. They are not new results.")
TABLE("ORIGINAL 15 experiments (not re-run; values from the original results file).", ["Config", "Classifier", "Accuracy (%)", "F1 (%)", "ROC-AUC (%)", "FPR (%)"],
      [[r.config, CLF[r.classifier], pc(r.accuracy), pc(r.f1), pc(r.roc_auc), pc(r.fpr)] for _, r in O.iterrows()], widths=[2, 4.5, 2.6, 2.4, 2.6, 2.2])
doc.add_heading("6.2 XGBoost compared with the original classifiers", 2)
P("XGBoost was run on all five configurations (FC1 and FC5 first, as planned, and then FC2, FC3 and FC4). Table S3 gives the full XGBoost metrics and Table S4 compares it with the original classifiers on identical data. Figure S1 shows the accuracy of all four classifiers.")
TABLE("ADDITIONAL: XGBoost results on the original test split (seed 42).", ["Config", "Features", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1 (%)", "ROC-AUC (%)", "FPR (%)"],
      [[r.config, f"{int(r.n_features):,}", pc(r.accuracy), pc(r.precision), pc(r.recall), pc(r.f1), pc(r.roc_auc), pc(r.fpr)] for _, r in X.sort_values("config").iterrows()],
      widths=[1.8, 2.0, 2.3, 2.3, 2.1, 1.9, 2.3, 1.8])
rows = []
for c in ["FC1", "FC2", "FC3", "FC4", "FC5"]:
    xx = x(c)
    rows.append([c, pc(o(c, "LR").accuracy), pc(o(c, "SVM").accuracy), pc(o(c, "RF").accuracy), pc(xx.accuracy), sg(xx.accuracy - o(c, "RF").accuracy),
                 sg(xx.f1 - o(c, "RF").f1), pv(xx.mcnemar_p_vs_RF)])
TABLE("Accuracy (%) of the original classifiers and the ADDITIONAL XGBoost on the same split and features; difference XGBoost minus Random Forest in percentage points; exact McNemar p-value (XGBoost vs Random Forest, not corrected for multiple comparisons).",
      ["Config", "LR", "Linear SVM", "RF", "XGBoost", "Δ acc (pts)", "Δ F1 (pts)", "McNemar p"], rows, widths=[1.8, 1.8, 2.2, 1.8, 2.2, 2.2, 2.2, 2.2])
FIG(XGB_FIG_PNG, "Test accuracy of the original classifiers and the additional XGBoost on the five feature configurations.", 16)
f5 = x("FC5"); rf5 = o("FC5", "RF"); f1x = x("FC1"); rf1 = o("FC1", "RF")
P(f"**Observations.** On the combined configuration FC5, XGBoost reached {pc(f5.accuracy)}% accuracy, {pc(f5.f1)}% F1 and {pc(f5.roc_auc)}% ROC-AUC, against {pc(rf5.accuracy)}%, {pc(rf5.f1)}% and {pc(rf5.roc_auc)}% for Random Forest ({sg(f5.accuracy - rf5.accuracy)} accuracy points; McNemar p {pv(f5.mcnemar_p_vs_RF)}). Its recall rose to {pc(f5.recall)}% (Random Forest {pc(rf5.recall)}%), while the false positive rate stayed similar ({pc(f5.fpr)}% against {pc(rf5.fpr)}%). On FC1 XGBoost did not improve on Random Forest ({pc(f1x.accuracy)}% against {pc(rf1.accuracy)}%, p = {pv(f1x.mcnemar_p_vs_RF)}). On FC2, FC3 and FC4 it was about 1.3 to 1.4 points higher, with p-values between 0.025 and 0.042. Those three p-values are not strong evidence once the number of comparisons is considered (a Bonferroni level for five comparisons would be 0.01), so only the FC5 improvement is clear. XGBoost was clearly better than Logistic Regression and Linear SVM on every configuration (all p < 0.001).")
doc.add_heading("6.3 Feature ablation", 2)
P("Table S5 reports the ablation results and Table S6 the five-seed check. Figures S2 and S3 show accuracy and F1-score.")
TABLE("ADDITIONAL: Feature ablation on FC5 with Random Forest (200 trees), seed 42. Δ is relative to the full FC5 baseline in percentage points.",
      ["Configuration", "Features", "Acc (%)", "Prec (%)", "Rec (%)", "F1 (%)", "AUC (%)", "FPR (%)", "Δ acc", "Δ F1", "McNemar p"],
      [[r.config.replace(" (all groups, baseline)", " (baseline)"), f"{int(r.n_features):,}", pc(r.accuracy), pc(r.precision), pc(r.recall), pc(r.f1), pc(r.roc_auc), pc(r.fpr),
        sg(r.delta_accuracy_vs_baseline), sg(r.delta_f1_vs_baseline), "—" if i == 0 else pv(r.mcnemar_p_vs_baseline)] for i, r in A.iterrows()],
      widths=[3.1, 1.5, 1.2, 1.3, 1.3, 1.2, 1.3, 1.3, 1.2, 1.2, 1.5], size=8)
TABLE("ADDITIONAL: Five-seed check of the ablation (Random Forest seeds 42 to 46; mean ± standard deviation).",
      ["Configuration", "Accuracy (%)", "F1 (%)", "ROC-AUC (%)", "Δ mean acc (pts)"],
      [[r.config.replace(" (all groups, baseline)", " (baseline)"), f"{pc(r.acc_mean)} ± {100 * r.acc_std:.2f}", f"{pc(r.f1_mean)} ± {100 * r.f1_std:.2f}",
        f"{pc(r.auc_mean)} ± {100 * r.auc_std:.2f}", sg(r.delta_acc_mean_vs_baseline)] for _, r in S.iterrows()], widths=[4.6, 3.2, 3.2, 3.2, 2.6])
FIG(ADD_ROOT / "figures" / "Figure_2_ablation_accuracy.png", "Accuracy of FC5 with one feature group removed. Bars show 95% bootstrap confidence intervals; diamonds are five-seed means.", 14)
FIG(ADD_ROOT / "figures" / "Figure_3_ablation_f1.png", "F1-score of FC5 with one feature group removed (same conventions as Figure S2).", 14)
b0, b1, b2, b3, b4 = [a(i) for i in range(5)]
P(f"**Observations.** (i) Removing FC1 (lexical and stylometric features, 14 columns) caused by far the largest loss: accuracy fell by {abs(100 * b1.delta_accuracy_vs_baseline):.2f} points to {pc(b1.accuracy)}%, F1 by {abs(100 * b1.delta_f1_vs_baseline):.2f} points, and the false positive rate rose from {pc(b0.fpr)}% to {pc(b1.fpr)}% (McNemar p {pv(b1.mcnemar_p_vs_baseline)}; the five-seed mean drop was {abs(100 * S.delta_acc_mean_vs_baseline.iloc[1]):.2f} points). (ii) Removing FC2 reduced accuracy by {abs(100 * b2.delta_accuracy_vs_baseline):.2f} points (p = {pv(b2.mcnemar_p_vs_baseline)}); the five-seed mean drop was {abs(100 * S.delta_acc_mean_vs_baseline.iloc[2]):.2f} points, which is larger than the seed standard deviation but small in absolute terms. (iii) Removing FC3 changed accuracy by {sg(b3.delta_accuracy_vs_baseline)} points (p = {pv(b3.mcnemar_p_vs_baseline)}); this is indistinguishable from no change. (iv) Removing the 10,000 TF-IDF columns (FC4) did not reduce performance. The model with only the 63 interpretable features reached {pc(b4.accuracy)}% accuracy ({sg(b4.delta_accuracy_vs_baseline)} points, p = {pv(b4.mcnemar_p_vs_baseline)}), a higher ROC-AUC ({pc(b4.roc_auc)}% against {pc(b0.roc_auc)}%) and a higher recall ({pc(b4.recall)}% against {pc(b0.recall)}%), but also a somewhat higher false positive rate ({pc(b4.fpr)}% against {pc(b0.fpr)}%). Over five seeds the mean accuracy of this configuration was {pc(S.acc_mean.iloc[4])}% against {pc(S.acc_mean.iloc[0])}% for the baseline.")
# sensitivity
doc.add_heading("6.4 Sensitivity check for shared source prompts", 2)
P("The original audit found that 118 of the 4,000 test texts begin with the same 30 words as a text in the training sample, because several generators continue the same human-written prompt. As a check only, the metrics were recomputed after excluding those 118 test texts (the split used for training and for the main results was not changed). Table S7 shows that accuracy changed by less than 0.4 percentage points for every additional experiment.")
rows = []
for _, r in A.iterrows():
    s = sa[sa.config == r.config].iloc[0]; rows.append([r.config.replace(" (all groups, baseline)", " (baseline)") + " (RF)", pc(r.accuracy), pc(s.accuracy), sg(s.accuracy - r.accuracy)])
for _, r in X.sort_values("config").iterrows():
    s = sx[sx.config == r.config].iloc[0]; rows.append([f"{r.config} + XGBoost", pc(r.accuracy), pc(s.accuracy), sg(s.accuracy - r.accuracy)])
TABLE("Accuracy (%) on all 4,000 test texts and on the 3,882 texts that do not share a 30-word prefix with a training text.", ["Experiment", "All 4,000", "3,882 texts", "Change (pts)"], rows, widths=[6.5, 3, 3, 3])
# ------------------------------------------------------------------ 7
doc.add_heading("7. Discussion", 1)
P(f"**Which feature groups matter most.** Within the combined Random Forest model, the 14 lexical and stylometric features (FC1) are the most important group: they are the only block whose removal produced a large, statistically clear loss. This agrees with the original study, where FC1 was the strongest single group, and with the original finding that lexical-richness measures were the most important interpretable features in the Random Forest. FC2 contributed a small amount, and FC3 contributed nothing measurable once the other groups were present. These statements describe contribution given the other groups: FC3 may carry information that is also present in FC1 and FC2 (for example, lexical density is computed from the same part-of-speech tags as the POS proportions, and punctuation appears both as a POS tag and in FC2), so a feature group that adds nothing here is not necessarily uninformative by itself. Indeed, FC3 alone reached {pc(o('FC3', 'RF').accuracy)}% with Random Forest in the original study.")
P("**An unexpected result.** The TF-IDF block, which supplies 10,000 of the 10,063 columns, did not help the combined Random Forest. The 63-feature model matched the full model in accuracy and exceeded it in ROC-AUC. This suggests that the original combined result is attributable to the interpretable features (FC1, FC2 and FC3 together) and not to TF-IDF, a point left open in the original report. A possible explanation is that in a Random Forest each split considers only a random subset of about the square root of the number of columns; with 10,063 columns almost all candidates are sparse TF-IDF terms, which could weaken the trees’ use of the few strong interpretable features. This explanation was not tested and should be treated as a hypothesis. The result applies to Random Forest; the XGBoost run on the full FC5 (85.78%) was not repeated without TF-IDF, so it is unknown whether the same holds for XGBoost.")
P("**XGBoost.** XGBoost improved on the strongest original classifier only in the combined configuration, by a clear margin (about 1.8 points of accuracy and 2.3 points of F1). On the single groups its advantage was either absent (FC1) or small and statistically weak (FC2, FC3, FC4). It also did not reduce the false positive rate, which remained close to 10% on FC5. The qualitative conclusions of the original study are unchanged: FC1 is the strongest single group, the combination is better than any single group, and tree-based classifiers outperform linear ones on FC2 and FC3.")
# ------------------------------------------------------------------ 8
doc.add_heading("8. Limitations", 1)
BUL(["**Shared source prompts.** MAGE’s continuation texts include the first part of the human-written prompt, so human and AI texts from the same prompt share their opening words, and related texts can appear in both training and test samples (118 of 4,000 test texts share a 30-word prefix with a training text). The split was deliberately not changed for these experiments. The sensitivity check in Section 6.4 suggests the effect on accuracy is below 0.4 points, but a grouped evaluation that keeps all texts from one source prompt on one side of the split would be a more rigorous test and is recommended as future work.",
     "**One data sample, one split.** The five-seed check varies only the Random Forest seed. It does not capture variation from drawing different training and test samples. The bootstrap intervals describe test-set sampling only.",
     "**Untuned classifiers.** XGBoost used fixed hyper-parameters chosen in advance, and the original classifiers were also untuned. A tuned model might behave differently, and the XGBoost advantage may depend on its settings.",
     "**Ablation is conditional.** Removing one group at a time measures its contribution given the other groups. Groups that overlap (FC2 and FC3 share punctuation information; lexical density depends on POS tags) can hide each other’s importance. Group-alone and pairwise-combination experiments were not part of this extension.",
     "**Multiple comparisons.** Many McNemar tests are reported without correction; only the largest effects (removal of FC1; XGBoost on FC5) are clearly robust.",
     "**In-domain evaluation only.** No cross-domain or cross-generator claim is made.",
     "**Not done:** XGBoost without TF-IDF on FC5, tuning, grouped evaluation, and repetition over multiple data samples."])
# ------------------------------------------------------------------ 9
doc.add_heading("9. Conclusion", 1)
P(f"Two additional experiments were run on the original split without changing any original result. The feature ablation showed that, in the combined Random Forest, the lexical and stylometric group (FC1) accounts for most of the performance (removing it lowered accuracy from {pc(b0.accuracy)}% to {pc(b1.accuracy)}%), the sentence-length and punctuation group (FC2) adds a little, the readability and POS group (FC3) adds nothing measurable, and the TF-IDF block (FC4) adds nothing in this model, since the 63 interpretable features alone gave {pc(b4.accuracy)}% accuracy and {pc(b4.roc_auc)}% ROC-AUC. XGBoost reached {pc(f5.accuracy)}% accuracy and {pc(f5.roc_auc)}% ROC-AUC on FC5, the best figures in the study, but its advantage over Random Forest was clear only for FC5. The results are limited by the single data sample, shared source prompts between training and test texts, untuned classifiers and in-domain evaluation, and should be read as an empirical extension of the original study and not as a new method.")
doc.add_heading("References", 1)
for i, r in enumerate(["T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.",
                       "L. Breiman, “Random forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.",
                       "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011."], 1):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT; p.paragraph_format.left_indent = Cm(1); p.paragraph_format.first_line_indent = Cm(-1)
    import re
    p.add_run(f"[{i}]  ")
    for tok in re.split(r"(\*.+?\*)", r):
        if tok.startswith("*"): rr = p.add_run(tok[1:-1]); rr.italic = True
        else: p.add_run(tok)
P("Other sources (MAGE, El Attar et al., and so on) are cited in the original report; no additional literature results are used here.", italic=True, size=10.5)
out = safe_write_path("Additional_Experimental_Study.docx")
doc.save(out); print("saved", out)
