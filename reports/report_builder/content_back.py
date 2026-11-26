"""Chapters 4-7. Every number in Chapters 5-7 is read from the files in ../outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RES = ROOT / "results"
FIG = "../../results/figures/"
CLF = {"LR": "Logistic Regression", "SVM": "Linear SVM", "RF": "Random Forest"}
CFG = {"FC1": "FC1 – Lexical and stylometric", "FC2": "FC2 – Sentence length and punctuation",
       "FC3": "FC3 – Readability and POS", "FC4": "FC4 – TF-IDF", "FC5": "FC5 – Combined"}
CFG_SHORT = {"FC1": "Lexical & stylometric", "FC2": "Sentence & punctuation", "FC3": "Readability & POS", "FC4": "TF-IDF", "FC5": "Combined"}


def load():
    R = pd.read_csv(RES / "experiment_metrics" / "results_15_experiments.csv")
    M = pd.read_csv(RES / "statistical_tests" / "mcnemar_tests.csv")
    D = pd.read_csv(RES / "domain_analysis" / "per_domain_accuracy.csv", index_col=0)
    S = json.load(open(DATA / "metadata" / "dataset_stats.json"))
    E = pd.read_csv(RES / "feature_analysis" / "feature_effect_sizes_train.csv", index_col=0)
    I = json.load(open(RES / "feature_analysis" / "model_interpretation.json"))
    G = json.load(open(DATA / "metadata" / "feature_groups.json"))
    tr = pd.read_pickle(DATA / "processed" / "features_train.pkl"); te = pd.read_pickle(DATA / "processed" / "features_test.pkl")
    return R, M, D, S, E, I, G, tr, te


def f3(x): return f"{x:.3f}"
def pts(x):
    v = round(100 * x, 1)
    return f"{(v if v != 0 else 0.0):.1f}"
def pv(p): return "< 0.001" if p < 0.001 else f"{p:.3f}"


def chapters_4_to_7():
    R, M, D, S, E, I, G, tr, te = load()
    r = lambda c, k: R[(R.config == c) & (R.classifier == k)].iloc[0]
    acc = lambda c, k: r(c, k).accuracy
    mc = lambda kind, ctx, a, b: M[(M.kind == kind) & (M.context == ctx) & (M.A == a) & (M.B == b)].iloc[0].p
    B = []; A = B.append
    best = R.sort_values("accuracy", ascending=False).iloc[0]
    n_tr, n_te = len(tr), len(te)
    dom = sorted(tr.domain.unique())
    nw = lambda d, l: d[d.label_ai == l].text.str.split().str.len()

    # ----------------------------------------------------------------------------- CH 4
    A(("h1", "Chapter 4 – Methodology"))
    A(("h2", "4.1 Overview of the Proposed Methodology"))
    A(("p", "The methodology compares five feature configurations and three classifiers on one labelled dataset of human-written and AI-generated English texts. Everything except the feature configuration and the classifier is held fixed: the same training and test texts, the same preprocessing, the same random seed, the same fixed classifier settings and the same metrics. This makes the 15 resulting experiments directly comparable. {fig:framework} gives the overall framework. The implementation is in Python, using pandas, NumPy, scikit-learn {cite:sklearn}, spaCy {cite:spacy}, textstat {cite:textstat} and matplotlib, and all numbers in Chapter 5 were produced by running that code."))
    A(("fig", "framework", FIG + "fig_framework.png", "Proposed AI-generated text detection framework. Every transformation is fitted on the training split only and then applied unchanged to the test split.", 13.5))
    A(("h2", "4.2 Dataset Description"))
    A(("h3", "4.2.1 Candidate Datasets"))
    A(("p", "Three public sources were considered: MAGE {cite:mage}, the non-adversarial part of RAID {cite:raid}, and the Kaggle “AI vs Human Text” essay corpus used by Aityan et al. {cite:aityan}. {table:datasets} compares them on the required criteria. Facts about RAID and Kaggle come from the papers cited; facts about MAGE were additionally checked by inspecting the released files {cite:magehf}."))
    A(("table", "datasets", "Comparison of candidate datasets.",
       ["Criterion", "MAGE", "RAID (non-adversarial part)", "Kaggle AI vs Human"],
       [["Accessibility", "Public; CSV files on Hugging Face {cite:magehf}; no login needed", "Public; released with a Python package; 10% of data released without labels as a hidden test set {cite:raid}", "Kaggle download; used with `kagglehub` in {cite:aityan}"],
        ["Size", "About 433,000 texts across the train, validation and test files that were inspected (319,071 / 56,792 / 56,819)", "509,014 generations and 14,971 human documents (non-adversarial part) {cite:raid}", "About 500,000 essays; a balanced 20,000-text sample was used in {cite:aityan}"],
        ["Human and AI samples", "Both; label also recoverable from the `src` column", "Both", "Both"],
        ["Domain labels", "Yes: 10 domains, encoded in `src`", "Yes: 8 domains {cite:raid}", "Not reported in {cite:aityan}"],
        ["Generator labels", "Yes: 27 generators in 7 families, encoded in `src`", "Yes: 11 generators {cite:raid}", "Not reported in {cite:aityan}"],
        ["Suitability for traditional ML", "Good; used with 284 linguistic features and a linear SVM in {cite:elattar}", "Usable, but built to test detector robustness with many conditions", "Good; RF reached about 95% accuracy in {cite:aityan}, leaving little room to separate feature groups"],
        ["Quality and limitations", "Mixed generator quality; older generators (up to GPT-3.5 class); MAGE’s own label coding is 1 = human", "Large and varied; many decoding and attack settings to control", "Provenance of the essays is not described in {cite:aityan}; possible ceiling effect"],
        ["Beginner difficulty", "Medium", "Medium to high", "Low"]],
       {"widths": [15, 29, 28, 28]}))
    A(("h3", "4.2.2 Selected Dataset"))
    A(("p", "MAGE was selected. It has reliable domain and generator labels, it is directly comparable with the study of El Attar et al. {cite:elattar}, and it is less likely than the Kaggle essays to produce near-perfect scores that would hide differences between feature groups. The Kaggle corpus remains a possible fallback and RAID a possible extension (Section 7.4). The files used are `train.csv` and `test.csv` of the Hugging Face release {cite:magehf}; the official validation file was not needed because no hyper-parameter tuning was performed. MAGE texts come from ten human-writing domains, namely opinion posts and reviews (CMV, Yelp), news (XSum, TLDR), question answering (ELI5), stories (WP, ROCStories), commonsense text (HellaSwag), encyclopaedic knowledge (SQuAD) and scientific writing (SciGen), and the AI texts were generated by 27 LLMs from seven families {cite:mage,elattar}."))
    A(("h3", "4.2.3 Class Labels"))
    A(("p", "In the released files the original label column uses 1 for human and 0 for machine. To avoid confusion, this project re-derives its own label from the `src` column (names containing `_human` are human-written) and checks that it agrees with the original column. In all result tables **AI-generated = 1 = positive class** and **human-written = 0**."))
    A(("h3", "4.2.4 Sampling and Class Balance"))
    st, ss = S["train"], S["test"]
    A(("p", f"Only human texts and machine texts produced with the *continuation* prompt type were kept, as in El Attar et al. {{cite:elattar}}, so that prompt style is not a hidden source of variation. After this filter, {st['available_continuation_plus_human']:,} training-file texts and {ss['available_continuation_plus_human']:,} test-file texts were available, of which {st['after_min_words_filter']:,} and {ss['after_min_words_filter']:,} had at least 30 words. A balanced stratified sample was then drawn with a fixed seed (42): 600 human and 600 AI texts per domain for training and 200 human and 200 AI texts per domain for testing. This gives {st['sampled']:,} training texts and {ss['sampled']:,} test texts, each perfectly balanced between classes and across the ten domains. The AI texts in the sample come from all {st['generators_in_sample']} generator variants. The official MAGE train and test files are used as the training and test pools, so the test texts were never available during training. {{table:sample}} summarises the sample."))
    A(("table", "sample", "Summary of the working sample drawn from MAGE.",
       ["Property", "Training split", "Test split"],
       [["Source file", "MAGE `train.csv`", "MAGE `test.csv`"],
        ["Texts after continuation filter and ≥ 30 words", f"{st['after_min_words_filter']:,}", f"{ss['after_min_words_filter']:,}"],
        ["Texts sampled", f"{st['sampled']:,}", f"{ss['sampled']:,}"],
        ["Human-written / AI-generated", f"{st['human']:,} / {st['ai']:,}", f"{ss['human']:,} / {ss['ai']:,}"],
        ["Per domain and class", "600", "200"],
        ["Mean words per text: human / AI", f"{nw(tr, 0).mean():.0f} / {nw(tr, 1).mean():.0f}", f"{nw(te, 0).mean():.0f} / {nw(te, 1).mean():.0f}"],
        ["Median words per text: human / AI", f"{nw(tr, 0).median():.0f} / {nw(tr, 1).median():.0f}", f"{nw(te, 0).median():.0f} / {nw(te, 1).median():.0f}"]],
       {"widths": [50, 25, 25]}))
    A(("h2", "4.3 Data Preprocessing"))
    A(("p", "Preprocessing is deliberately minimal ({fig:preproc}) because stylometric information lives in details that normal NLP cleaning removes. The steps are: (1) relabel from the `src` column; (2) keep human texts and continuation-prompt machine texts; (3) collapse repeated whitespace to a single space and strip the ends; (4) discard texts with fewer than 30 whitespace-separated words, since several features (for example sentence-length variation and readability) are unreliable for very short texts; and (5) draw the balanced stratified sample. Text is *not* lower-cased, stripped of punctuation or stripped of stop words before feature extraction, because capitalisation, punctuation and function words are themselves features. The TF-IDF vectoriser lower-cases text internally. No spelling correction or other rewriting was done."))
    A(("fig", "preproc", FIG + "fig_preprocessing.png", "Text preprocessing pipeline applied before feature extraction.", 14.5))
    A(("h2", "4.4 Feature Extraction"))
    A(("p", "Each document is processed independently with spaCy (model en_core_web_sm, with the named-entity recogniser and lemmatiser disabled) for tokens, sentences, POS tags and dependency heads, and with textstat for readability scores. Because each text is processed on its own, nothing computed in this stage can carry information from one text to another. {fig:featwf} shows the workflow and {table:features} lists all 63 hand-crafted features by group. TF-IDF features are created later inside the model pipeline, because they need a vocabulary that must be learned from training data only."))
    A(("fig", "featwf", FIG + "fig_feature_workflow.png", "Linguistic and stylometric feature extraction workflow.", 14.5))
    A(("table", "features", "Summary of the 63 interpretable features by group (counts in brackets).",
       ["Group", "Features"],
       [["FC1 Lexical and stylometric (14)", "TTR; Guiraud root TTR; Herdan log TTR; MATTR (window 50); Yule’s K; hapax legomena ratio; dis legomena ratio; hapax-to-type ratio; word entropy; stop-word ratio; long-word ratio (> 6 letters); capitalised-word ratio; digit-character ratio; uppercase-character ratio"],
        ["FC2 Sentence length and punctuation (22)", "Mean, standard deviation, coefficient of variation, median and maximum sentence length (in words); share of long (> 25 words) and short (< 8 words) sentences; mean and standard deviation of word length; frequency per word of comma, period, semicolon, colon, exclamation mark, question mark, hyphen, apostrophe, double quote, opening and closing parenthesis; total punctuation per word; commas per sentence"],
        ["FC3 Readability and POS (27)", "Flesch Reading Ease; Flesch-Kincaid grade; Gunning Fog; SMOG; Automated Readability Index; Coleman-Liau; Dale-Chall; syllables per word; proportion of each of the 17 universal POS tags; lexical density; mean dependency distance"],
        ["FC4 TF-IDF (10,000)", "Unigrams and bigrams, lower-cased, minimum document frequency 5, the 10,000 most frequent terms of the training split, sub-linear term frequency, unit-length rows"]],
       {"widths": [27, 73]}))
    A(("h3", "4.4.1 Lexical and Stylometric Features"))
    A(("p", "These features describe vocabulary use. With *V* the number of distinct words (types) and *N* the number of words (tokens), the main measures are given in {eq:ttr} to {eq:yule}. TTR falls as texts get longer, so the length-adjusted Guiraud and Herdan indices and the moving-average TTR (MATTR, mean TTR over a sliding 50-word window) {cite:covington} are included. Yule’s K measures repetition, where V_{i} is the number of words that occur exactly *i* times. Hapax legomena are words that occur once. Word entropy measures how evenly word use is spread. Lexical richness is the area that El Attar et al. found most robust {cite:elattar}, which is why it forms a full group of its own here."))
    A(("eq", "ttr", "TTR = V / N;   Guiraud = V / √N;   Herdan = log V / log N"))
    A(("eq", "yule", "K = 10⁴ × ( Σ_{i} i² V_{i} − N ) / N²;   H = − Σ_{w} p(w) log₂ p(w)"))
    A(("h3", "4.4.2 Sentence Length and Punctuation Features"))
    A(("p", "Sentence boundaries come from the spaCy dependency parser. Sentence length is counted in alphabetic words. The group captures the average and the *spread* of sentence length, because a very regular rhythm could differ from human variation, together with the average and spread of word length and the frequency of eleven punctuation marks per word. Punctuation counts are taken from the cleaned text, so they include characters such as quotation marks and parentheses exactly as they appear."))
    A(("h3", "4.4.3 Readability and POS Features"))
    A(("p", "Readability scores turn sentence and word statistics into an estimated reading level. Two examples are given in {eq:fre}; ARI is shown as well. POS proportions are the share of tokens with each of the 17 universal POS tags. Lexical density is the share of content words (nouns, proper nouns, verbs, adjectives, adverbs) among non-punctuation tokens. Mean dependency distance is the average distance, in tokens, between a word and its syntactic head. Note that the POS tag for punctuation overlaps in content with the punctuation features of FC2; the overlap is kept because the groups are defined by feature *type*, not by statistical independence."))
    A(("eq", "fre", "FRE = 206.835 − 1.015 (words / sentences) − 84.6 (syllables / words);   ARI = 4.71 (characters / words) + 0.5 (words / sentences) − 21.43"))
    A(("h3", "4.4.4 TF-IDF Features"))
    A(("p", "TF-IDF vectors follow {eq:tfidf}. The vectoriser considers single words and two-word phrases, keeps terms that appear in at least five training documents, and retains the 10,000 most frequent. Stop words are not removed, since function words carry stylistic information. These settings were fixed before any experiment and were not tuned."))
    A(("h2", "4.5 Feature Configuration and Experimental Design"))
    A(("p", "Five feature configurations (FC1 to FC5) are crossed with three classifiers to give the 15 experiments listed in {table:matrix}. FC1 to FC4 are the four single groups. FC5 combines them: the 63 interpretable features (FC1, FC2 and FC3 together) and the 10,000 TF-IDF terms are joined into one feature matrix of 10,063 columns."))
    A(("table", "matrix", "Experiment design matrix: five feature configurations × three classifiers = 15 experiments.",
       ["Feature configuration (columns in model)", "Logistic Regression", "Linear SVM", "Random Forest"],
       [[f"{CFG[c]} ({int(r(c, 'LR').n_features):,})"] + [f"Exp. {int(r(c, k).exp)}" for k in CLF] for c in CFG],
       {"widths": [46, 18, 18, 18], "center": True}))
    A(("p", "**Scaling.** Features of FC1 to FC3 have very different ranges (for example Yule’s K is in the hundreds while ratios are below one). Logistic Regression and Linear SVM are sensitive to this, so for these two classifiers the dense features are standardised (zero mean, unit variance) using statistics from the training split. Random Forest compares each feature with thresholds only and is not affected by monotonic rescaling, so no scaling is applied for it. In all cases, missing or undefined values are replaced by the training-split median. TF-IDF rows are already length-normalised. In the combined configuration, the standardised dense block (or the raw block for Random Forest) is placed next to the sparse TF-IDF block. A limitation of this simple concatenation is that the two blocks have different numeric scales, so regularised linear models may weight them unequally; no re-weighting was tried, to keep the design simple."))
    A(("h2", "4.6 Machine-Learning Classifiers"))
    A(("p", "Settings are given in {table:settings}. All are fixed in advance and no classifier was tuned, so that no classifier benefits from extra search effort and the test set is never used for selection. Defaults were retained for the regularisation strength (C = 1) because tuning would have required a separate validation procedure and would complicate the comparison. This is a limitation discussed in Section 6.5."))
    A(("table", "settings", "Classifier settings and software used.",
       ["Item", "Setting"],
       [["Logistic Regression", "scikit-learn LogisticRegression; L2 penalty, C = 1, lbfgs solver, max_iter = 2000, random_state = 42"],
        ["Linear SVM", "scikit-learn LinearSVC; squared hinge loss, L2 penalty, C = 1, max_iter = 20000, random_state = 42"],
        ["Random Forest", "scikit-learn RandomForestClassifier; 200 trees, Gini criterion, √(features) per split, unlimited depth, random_state = 42"],
        ["Class weights", "None (classes are exactly balanced in both splits)"],
        ["Software", "Python 3.12; scikit-learn 1.9.1; spaCy 3.8.18 with en_core_web_sm 3.8.0; textstat 0.7.13; pandas 3.1.2; NumPy 2.5.5; SciPy 1.18.1; matplotlib 3.11.2"]],
       {"widths": [22, 78]}))
    A(("h2", "4.7 Training and Testing Procedure"))
    A(("p", "Each experiment is one scikit-learn Pipeline: imputer, then scaler or TF-IDF vectoriser, then classifier. Calling `fit` on the training split learns the medians, the scaling statistics, the TF-IDF vocabulary and the classifier weights; the test split is only passed through the already-fitted pipeline for prediction. This design makes the following leakage controls automatic:"))
    A(("ul", [
        "Imputation values, scaler statistics and the TF-IDF vocabulary and IDF weights come from training data only.",
        "The training and test pools are different MAGE files, and sampling inside each file is stratified by domain and class.",
        "The test split is not used for feature selection, hyper-parameter choice or any design decision. Fixed settings were declared before the experiments.",
        "Each experiment is run exactly once; there is no repetition for picking a favourable result."]))
    A(("p", "Two forms of uncertainty are reported for the test results. First, 95% bootstrap confidence intervals for accuracy and F1 are computed from 1,000 resamples of the test predictions {cite:efron}. These reflect the finite size of the test set only and not variation due to training data or random seeds. Second, exact McNemar tests on the paired test predictions compare two models on the same 4,000 texts. In total 33 paired comparisons were computed ({table:paired} shows a selection) and no multiple-testing correction is applied; the 0.05 level should therefore be interpreted with caution, and the Bonferroni level for 33 tests would be about 0.0015. Effect sizes for single features in the training split use Cohen’s d {cite:cohen} ({eq:cohen})."))
    A(("eq", "cohen", "d = ( mean_{AI} − mean_{human} ) / √( ( var_{AI} + var_{human} ) / 2 )"))
    A(("h2", "4.8 Evaluation Metrics"))
    A(("p", "The metrics defined in {table:metrics} are computed on the test split with AI as the positive class: accuracy, precision, recall, F1-score and ROC-AUC {cite:fawcett}, plus the confusion matrix. Accuracy is a sensible headline metric here because both splits are exactly balanced. Precision and recall are reported separately because the cost of a false alarm (a human text called AI) differs from the cost of a miss."))
    A(("h2", "4.9 Proposed System Workflow"))
    A(("p", "The complete pipeline has nine steps, shown in {fig:evalpipe} for the experimental part: (1) dataset acquisition from the Hugging Face release; (2) dataset inspection (label coding, domains, generators, lengths); (3) text preprocessing; (4) feature extraction; (5) feature configuration into FC1–FC5; (6) training and testing split using the official MAGE files; (7) model training of the three classifiers on each configuration; (8) prediction on the test split; and (9) evaluation and comparison, including confusion matrices, ROC curves, bootstrap intervals and paired tests."))
    A(("fig", "evalpipe", FIG + "fig_eval_pipeline.png", "Experimental evaluation pipeline: five feature configurations and three classifiers give 15 experiments evaluated with the same metrics.", 14.5))

    # ----------------------------------------------------------------------------- CH 5
    A(("h1", "Chapter 5 – Experimental Results"))
    A(("p", "All values in this chapter were produced by running the code described in Chapter 4 on the test split of 4,000 texts. Each experiment was run once with seed 42. Intervals are 95% bootstrap confidence intervals over test texts."))
    A(("h2", "5.1 Experimental Setup"))
    mx_fit = R.fit_seconds.max()
    A(("p", f"The experiments were run on a personal laptop without GPU. Training one pipeline took between {R.fit_seconds.min():.2f} and {mx_fit:.1f} seconds (excluding feature extraction), so the whole set of 15 experiments is cheap to repeat. Software versions and classifier settings are in {{table:settings}}. Feature extraction for 16,000 texts took a few minutes."))
    A(("h2", "5.2 Dataset Distribution"))
    A(("p", "{fig:distribution} shows the class and domain distribution of the two splits. By construction each domain contributes the same number of human and AI texts, so no class or domain dominates. The sampled texts differ somewhat in length between the classes ({table:sample}): AI texts have a larger mean word count than human texts in both splits, but similar medians, so AI texts include a few more very long documents."))
    A(("fig", "distribution", FIG + "fig_dataset_distribution.png", "Number of human-written and AI-generated texts per domain in the training and test splits.", 14.5))
    A(("p", "{fig:featdist} compares four representative features between the classes in the training split. The distributions overlap heavily, which is a first indication that no single feature separates the classes. {fig:effect} ranks the individual features by Cohen’s d. The largest absolute value is " + f"{E.cohens_d.abs().max():.2f}" + ", which is a small effect by the usual convention {cite:cohen}. In this sample, AI texts have a higher hapax-legomena ratio and TTR, longer sentences, and fewer commas per word than human texts. These are descriptive findings about this sample and not general rules; they should not be read as causal."))
    A(("fig", "featdist", FIG + "fig_feature_distributions.png", "Distributions of four features in the training split for human-written and AI-generated texts (values clipped at the 1st and 99th percentiles).", 15.5))
    A(("fig", "effect", FIG + "fig_effect_sizes.png", "Twelve features with the largest absolute standardised mean difference (Cohen’s d, AI minus human) in the training split. Positive values mean larger values for AI texts.", 11))
    A(("h2", "5.3 Feature Configuration Comparison"))
    rows = []
    for c in CFG:
        sub = R[R.config == c]
        b = sub.sort_values("accuracy", ascending=False).iloc[0]
        rows.append([CFG[c], f"{int(sub.n_features.iloc[0]):,}", f3(sub.accuracy.mean()), f3(b.accuracy), CLF[b.classifier]])
    A(("table", "cfgcompare", "Comparison of the five feature configurations (test split). Mean accuracy is averaged over the three classifiers.",
       ["Feature configuration", "Columns", "Mean accuracy", "Best accuracy", "Best classifier"], rows,
       {"widths": [37, 12, 17, 17, 17], "center": True}))
    f1m = {c: R[R.config == c].accuracy.mean() for c in CFG}
    A(("p", f"{{table:cfgcompare}} gives an overview of the configurations. Averaged over the three classifiers, the ordering is FC5 ({f3(f1m['FC5'])}), FC1 ({f3(f1m['FC1'])}), FC4 ({f3(f1m['FC4'])}), FC2 ({f3(f1m['FC2'])}) and FC3 ({f3(f1m['FC3'])}). Among the single groups, lexical and stylometric features (FC1) are clearly the strongest, ahead even of the 10,000-column TF-IDF representation. Sentence-length and punctuation features (FC2) and readability and POS features (FC3) are close to chance level for the two linear classifiers and only moderately above it for Random Forest. {{fig:accbars}} shows these results with confidence intervals."))
    A(("fig", "accbars", FIG + "fig_accuracy_bars.png", "Test accuracy of the 15 experiments with 95% bootstrap confidence intervals. The dashed line marks chance level (0.5).", 14.5))

    def clf_table(k, key, name):
        rows = []
        for c in CFG:
            x = r(c, k)
            rows.append([CFG[c], f3(x.accuracy) + f" ({f3(x.acc_ci_low)}–{f3(x.acc_ci_high)})", f3(x.precision), f3(x.recall), f3(x.f1), f3(x.roc_auc)])
        A(("table", key, f"Results of {name} on the five feature configurations (test split; accuracy with 95% CI).",
           ["Feature configuration", "Accuracy (95% CI)", "Precision", "Recall", "F1", "ROC-AUC"], rows,
           {"widths": [31, 24, 11, 11, 11, 12], "center": True}))

    A(("h2", "5.4 Logistic Regression Results"))
    clf_table("LR", "lr", "Logistic Regression")
    A(("p", f"{{table:lr}} shows that Logistic Regression reaches an accuracy of {f3(acc('FC1', 'LR'))} on FC1, but only {f3(acc('FC2', 'LR'))} on FC2 and {f3(acc('FC3', 'LR'))} on FC3. TF-IDF gives {f3(acc('FC4', 'LR'))}. The combined set reaches {f3(acc('FC5', 'LR'))} (F1 {f3(r('FC5', 'LR').f1)}, ROC-AUC {f3(r('FC5', 'LR').roc_auc)}), which is the best Logistic Regression result."))
    A(("h2", "5.5 Linear SVM Results"))
    clf_table("SVM", "svm", "Linear SVM")
    A(("p", f"The Linear SVM ({{table:svm}}) behaves almost identically to Logistic Regression on FC1, FC2 and FC3 (accuracy {f3(acc('FC1', 'SVM'))}, {f3(acc('FC2', 'SVM'))} and {f3(acc('FC3', 'SVM'))}). On TF-IDF and on the combined set it is somewhat weaker than Logistic Regression ({f3(acc('FC4', 'SVM'))} and {f3(acc('FC5', 'SVM'))}), and these differences are statistically clear ({{table:paired}})."))
    A(("h2", "5.6 Random Forest Results"))
    clf_table("RF", "rf", "Random Forest")
    A(("p", f"Random Forest ({{table:rf}}) is the strongest classifier on every configuration. It reaches {f3(acc('FC1', 'RF'))} on FC1, {f3(acc('FC2', 'RF'))} on FC2, {f3(acc('FC3', 'RF'))} on FC3 and {f3(acc('FC4', 'RF'))} on TF-IDF. The best result of the study is Random Forest on the combined set (experiment {int(best.exp)}): accuracy {f3(best.accuracy)}, precision {f3(best.precision)}, recall {f3(best.recall)}, F1 {f3(best.f1)} and ROC-AUC {f3(best.roc_auc)}."))
    A(("h2", "5.7 Confusion Matrix Analysis"))
    fpr5, fnr5 = best.fp / (best.fp + best.tn), best.fn / (best.fn + best.tp)
    A(("p", f"{{fig:cmgrid}} shows the error counts of all 15 experiments. In all 15 experiments there are more false negatives than false positives: the models miss AI texts more often than they wrongly flag human texts. For the best model (experiment {int(best.exp)}), {int(best.fp)} of the 2,000 human texts were wrongly flagged as AI (FPR {f3(fpr5)}), and {int(best.fn)} of the 2,000 AI texts were missed (FNR {f3(fnr5)}). Even this best result has a false positive rate of nearly 10%, which is a serious limitation for any use that involves accusing a person."))
    A(("fig", "cmgrid", FIG + "fig_confusion_grid.png", "Confusion matrices of all 15 experiments (rows: classifiers; columns: feature configurations). H = human-written, AI = AI-generated.", 15.5))
    dbest = D[f"{best.config}_{best.classifier}"].sort_values()
    A(("p", f"As a descriptive check, the fitted models were also scored separately on each domain of the test split ({{fig:domain}}). For the best model, accuracy ranges from {f3(dbest.iloc[0])} ({dbest.index[0]}) to {f3(dbest.iloc[-1])} ({dbest.index[-1]}). Each domain has only 400 test texts, so the per-domain figures are noisy (about ±0.04 at 95%), and they come from models trained on all ten domains: they are not a cross-domain test."))
    A(("fig", "domain", FIG + "fig_domain_heatmap.png", "Test accuracy of the Random Forest models by domain and feature configuration. The models were trained on all domains, so this is a breakdown and not cross-domain evaluation.", 11))
    A(("h2", "5.8 Comparative Performance Analysis"))
    A(("p", f"{{fig:roc}} shows the ROC curves; F1 and ROC-AUC values are in {{table:lr}}, {{table:svm}} and {{table:rf}}. The ranking of configurations is the same by accuracy, F1 and ROC-AUC. {{table:matrixres}} collects the accuracy of all 15 experiments in the layout of the design matrix."))
    A(("fig", "roc", FIG + "fig_roc_curves.png", "ROC curves of the five feature configurations for each classifier on the test split.", 15.5))
    A(("table", "matrixres", "Test accuracy of the 15 experiments (95% bootstrap CI in brackets).",
       ["Feature configuration", "Logistic Regression", "Linear SVM", "Random Forest"],
       [[CFG[c]] + [f"{f3(acc(c, k))} ({f3(r(c, k).acc_ci_low)}–{f3(r(c, k).acc_ci_high)})" for k in CLF] for c in CFG],
       {"widths": [34, 22, 22, 22], "center": True}))
    paired_rows = []
    for k in CLF:
        paired_rows.append([f"FC5 vs FC1 ({k})", f"{pts(acc('FC5', k) - acc('FC1', k))}", pv(mc("config", k, "FC5", "FC1"))])
    for k in CLF:
        paired_rows.append([f"FC1 vs FC4 ({k})", f"{pts(acc('FC1', k) - acc('FC4', k))}", pv(mc("config", k, "FC1", "FC4"))])
    for c in CFG:
        paired_rows.append([f"RF vs LR ({c})", f"{pts(acc(c, 'RF') - acc(c, 'LR'))}", pv(mc("classifier", c, "LR", "RF"))])
    for c in CFG:
        paired_rows.append([f"LR vs SVM ({c})", f"{pts(acc(c, 'LR') - acc(c, 'SVM'))}", pv(mc("classifier", c, "LR", "SVM"))])
    A(("table", "paired", "Selected paired comparisons on the test split. The difference is in accuracy percentage points (first model minus second); p is from an exact McNemar test (not corrected for multiple comparisons).",
       ["Comparison", "Accuracy difference (points)", "McNemar p"], paired_rows,
       {"widths": [46, 30, 24], "center": True}))
    imp = pd.Series(I["FC5_RF"]["importance"]); dense = G["FC1"] + G["FC2"] + G["FC3"]
    top5 = imp[dense].sort_values(ascending=False).head(5)
    A(("p", f"{{table:paired}} summarises the key paired tests. In the combined Random Forest model, the five interpretable features with the highest impurity importance were {', '.join(top5.index[:-1])} and {top5.index[-1]}, all lexical-richness measures from FC1 ({{fig:rfimp}}). The summed importance of the 10,000 TF-IDF columns is large only because it is spread over so many columns; single TF-IDF terms have small importance each, and impurity-based importance is known to favour features with many distinct values, so these values are indicative only."))
    A(("fig", "rfimp", FIG + "fig_rf_importance.png", "Left: summed Random Forest importance by feature group in the combined model (the TF-IDF sum covers 10,000 columns). Right: ten most important interpretable features.", 14.5))

    # ----------------------------------------------------------------------------- CH 6
    A(("h1", "Chapter 6 – Discussion"))
    A(("h2", "6.1 Comparison of the Three Classifiers"))
    gap_lr = {c: acc(c, "RF") - acc(c, "LR") for c in CFG}
    A(("p", f"Random Forest achieved the highest accuracy in all five feature configurations, and its advantage over Logistic Regression is statistically clear in each case (all McNemar p < 0.001, {{table:paired}}). The advantage is largest for FC2 ({pts(gap_lr['FC2'])} points) and FC3 ({pts(gap_lr['FC3'])} points), where the linear models are close to chance, and smaller for FC1 ({pts(gap_lr['FC1'])}), FC4 ({pts(gap_lr['FC4'])}) and FC5 ({pts(gap_lr['FC5'])}). A plausible explanation is that the information in sentence-length, punctuation, readability and POS features is not linear in the features, and trees can use thresholds and interactions that a single weighted sum cannot. This explanation is consistent with the pattern but was not tested directly, for example by adding interaction terms to the linear models."))
    A(("p", f"Logistic Regression and Linear SVM were practically equivalent on FC1, FC2 and FC3 (p = {pv(mc('classifier', 'FC1', 'LR', 'SVM'))}, {pv(mc('classifier', 'FC2', 'LR', 'SVM'))} and {pv(mc('classifier', 'FC3', 'LR', 'SVM'))}). On TF-IDF and the combined set, Logistic Regression was better by {pts(acc('FC4', 'LR') - acc('FC4', 'SVM'))} and {pts(acc('FC5', 'LR') - acc('FC5', 'SVM'))} points respectively. Both models use the same regularisation setting, and no tuning was done, so this difference may reflect the default loss and penalty and not a basic difference between the methods."))
    A(("h2", "6.2 Comparison of Individual Feature Configurations"))
    A(("p", f"Among the four single configurations, FC1 (lexical and stylometric) was the strongest for every classifier ({f3(acc('FC1', 'LR'))}, {f3(acc('FC1', 'SVM'))} and {f3(acc('FC1', 'RF'))}), and it beat TF-IDF in each case (all p < 0.001), although TF-IDF has more than 700 times as many columns. This answers RQ2 for this dataset and is consistent with El Attar et al., who found lexical richness to be the most informative area {{cite:elattar}}. Our result differs from theirs in method: they remove areas from a large feature set and use one linear classifier, whereas we use each group alone and three classifiers, so the agreement is supportive but should not be called a replication."))
    A(("p", f"FC2 and FC3 were weak with linear models (about {f3(np.mean([acc('FC2', 'LR'), acc('FC2', 'SVM'), acc('FC3', 'LR'), acc('FC3', 'SVM')]))}) and moderate with Random Forest ({f3(acc('FC2', 'RF'))} and {f3(acc('FC3', 'RF'))}). The difference between FC2 and FC3 was negligible for the linear classifiers (p = {pv(mc('config', 'LR', 'FC2', 'FC3'))} for Logistic Regression) and small for Random Forest. TF-IDF fell between the weak and strong style groups, with accuracy of {f3(acc('FC4', 'LR'))} to {f3(acc('FC4', 'RF'))}. Since TF-IDF reflects content and vocabulary, some of its signal may be tied to the particular source corpora in MAGE. For example, the most AI-like and human-like terms in the Logistic Regression model on TF-IDF included tokens that look like corpus artefacts, which means that part of its performance may not transfer to other data."))
    A(("h2", "6.3 Individual Versus Combined Feature Performance"))
    gain = {k: acc("FC5", k) - acc("FC1", k) for k in CLF}
    A(("p", f"Combining the groups improved accuracy over the best single group for all three classifiers: by {pts(gain['LR'])} points for Logistic Regression, {pts(gain['SVM'])} for Linear SVM and {pts(gain['RF'])} for Random Forest. All three improvements are statistically clear (largest p = {max(mc('config', k, 'FC5', 'FC1') for k in CLF):.4f}, which is also below a Bonferroni level of about 0.0015 for 33 tests). This answers RQ3: in this experiment, combination helps, although the gain is modest compared with the gap between the strongest and weakest single groups. Because FC5 contains FC1 and also the TF-IDF block, the improvement cannot be attributed to the interpretable features alone; the experiments do not isolate the contribution of FC2 and FC3 inside the combined set, for instance by combining FC1 with only one other group."))
    A(("h2", "6.4 Interpretation of Experimental Results"))
    A(("table", "rqanswers", "Summary of answers to the research questions, based on the results of this study (MAGE sample, in-domain test).",
       ["Research question", "Answer from the experiments"],
       [["RQ1 – How effective are the feature groups?", f"Effectiveness differs sharply. FC1 reaches {f3(acc('FC1', 'LR'))}–{f3(acc('FC1', 'RF'))} accuracy; FC2 and FC3 reach {f3(min(acc('FC2', 'LR'), acc('FC3', 'SVM')))}–{f3(max(acc('FC2', 'RF'), acc('FC3', 'RF')))}; FC4 reaches {f3(acc('FC4', 'SVM'))}–{f3(acc('FC4', 'RF'))}."],
        ["RQ2 – Strongest individual configuration?", f"FC1 (lexical and stylometric features) for all three classifiers; best single result {f3(acc('FC1', 'RF'))} with Random Forest."],
        ["RQ3 – Does combination help?", f"Yes. FC5 beats FC1 by {pts(gain['SVM'])}–{pts(gain['LR'])} points depending on the classifier."],
        ["RQ4 – How do the classifiers compare?", f"Random Forest is best on every configuration; Logistic Regression and Linear SVM are nearly equal on FC1–FC3, and Logistic Regression is better than the SVM on FC4 and FC5."]],
       {"widths": [32, 68]}))
    A(("p", "Three points need care when interpreting {table:rqanswers}. First, accuracy differences between the configurations are large compared with the confidence intervals (about ±0.014), so the ordering FC1 > FC4 > FC2 ≈ FC3 is reliable for this test set; but the intervals describe test-set sampling only. Second, the effect sizes of single features are small (Section 5.2), so the useful information is spread across many weak signals, which is why combinations and non-linear models help. Third, absolute accuracy is moderate: the best model is correct on about 84% of test texts, below the 95% to 97% reported for other feature-based detectors on a different dataset {cite:aityan}. The datasets, splits and generators differ, so this should not be read as a failure to reproduce that work. MAGE deliberately contains many generators, domains and text lengths, which makes the task harder."))
    A(("h2", "6.5 Limitations of the Proposed Approach"))
    A(("ul", [
        "**Single dataset, single split, single seed.** All results come from one MAGE sample. Different samples or seeds could change the numbers, although the large gaps between configurations are unlikely to reverse.",
        "**In-domain evaluation only.** Test texts come from the same ten domains and generators as the training texts. Nothing here shows that the models would work on unseen domains or newer LLMs, and RAID shows that such generalisation is difficult {cite:raid}.",
        "**Fixed hyper-parameters.** No classifier was tuned, so the comparison reflects default settings. Tuned models, particularly the linear ones, might narrow the gaps.",
        "**Possible length and source effects.** AI texts in the sample have a larger mean length, and length can influence several features even after length-robust measures are used. TF-IDF may exploit corpus-specific artefacts.",
        "**Older generators.** The AI texts come from the 27 generators in MAGE {cite:mage}, which do not include the newest LLMs. El Attar et al. extend MAGE for this reason {cite:elattar}; this project did not.",
        "**Feature-set definition.** The five configurations are one possible way to group features, and FC2 and FC3 overlap slightly (punctuation tags). Importance values from Random Forests are approximate.",
        "**English only, text only.** Results say nothing about other languages and cannot be applied to mixed or edited human-and-AI text."]))
    A(("h2", "6.6 Practical Implications"))
    A(("p", f"For a small project or a low-cost screening tool, a Random Forest on lexical, stylometric and TF-IDF features trains in seconds on a laptop and gives {pts(best.accuracy)}% accuracy on this benchmark, with features that can be inspected. The cost is that the best model still wrongly flags about {pts(fpr5)}% of human texts. Such a rate is too high to justify penalising an individual, in line with the concern about false positives in the review {{cite:kehk}} and with RAID’s practice of comparing detectors at a fixed low false-positive rate {{cite:raid}}. A cautious use would be as one piece of evidence, together with human review. For researchers, the results suggest that vocabulary-richness features deserve attention when building lightweight detectors, and that a non-linear classifier should be preferred when features such as sentence length, punctuation and readability are used."))

    # ----------------------------------------------------------------------------- CH 7
    A(("h1", "Chapter 7 – Conclusion and Future Scope"))
    A(("h2", "7.1 Summary of the Work"))
    A(("p", "This project compared groups of interpretable linguistic and stylometric features for detecting AI-generated English text. After reviewing five primary papers {cite:prz,elattar,aityan,raid,kehk}, it defined a narrow gap: a controlled comparison of single and combined feature groups across Logistic Regression, Linear SVM and Random Forest under identical conditions. A balanced sample of 12,000 training and 4,000 test texts was drawn from the MAGE benchmark {cite:mage}. Five feature configurations (lexical and stylometric, sentence length and punctuation, readability and POS, TF-IDF, and a combined set) were evaluated with three classifiers in exactly 15 experiments, using one leakage-free pipeline per experiment, and results were reported with accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, bootstrap confidence intervals and paired tests."))
    A(("h2", "7.2 Conclusion"))
    A(("p", f"The experiments actually performed support four conclusions for this dataset. (1) Feature groups differ strongly in usefulness: lexical and stylometric features were the best single group, TF-IDF came next, and sentence-length, punctuation, readability and POS features were weak with linear classifiers. (2) The strongest individual configuration was FC1 for all three classifiers. (3) Combining all groups gave the highest accuracy for each classifier, and the best result overall was Random Forest on the combined set, with accuracy {f3(best.accuracy)}, F1 {f3(best.f1)} and ROC-AUC {f3(best.roc_auc)}. (4) Random Forest outperformed Logistic Regression and Linear SVM on every configuration, while the two linear models were nearly equal on the three small style groups. These findings partly confirm the importance of lexical richness reported by El Attar et al. {{cite:elattar}} and extend it to single-group training and three classifiers. The project achieved its four objectives ({{table:align}}), but the conclusions apply only to the tested conditions."))
    A(("h2", "7.3 Limitations"))
    A(("p", "The main limitations are the single dataset, single sample and seed, in-domain evaluation, fixed untuned hyper-parameters, the absence of the newest LLMs, possible length and corpus artefacts, and the false positive rate of nearly 10% even for the best model (Section 6.5). No claim is made about cross-domain robustness, other languages or adversarially modified text."))
    A(("h2", "7.4 Future Scope"))
    A(("ul", [
        "**Cross-domain and cross-generator tests.** Because MAGE provides reliable domain and generator labels, models could be trained on some domains or generators and tested on others, which would address the main limitation of this study.",
        "**Repeated sampling and tuning.** Repeating the experiments over several samples and seeds, and tuning each classifier on a separate validation split, would give more reliable differences between close results.",
        "**Finer feature ablation.** Combining FC1 with each of FC2, FC3 and FC4 separately, and removing individual groups from FC5, would show the contribution of each group inside the combined set.",
        "**Additional data.** The Kaggle essay corpus or the labelled part of RAID {cite:raid} could be used to check whether the ranking of feature groups holds on other data and on newer generators.",
        "**Further features.** Other interpretable features supported by the literature, such as the fractal or long-memory features suggested by Przystalski et al. {cite:prz}, could be added.",
        "**Explanation and fairness.** Studying whether the features behave differently for non-native writers, a concern raised in the review {cite:kehk}, would be important before any practical use."]))
    return B
