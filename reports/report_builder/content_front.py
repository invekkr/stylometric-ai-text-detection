"""Preliminary pages, references and Chapters 1-3."""

TITLE = "A Comparative Study of Stylometric and Linguistic Feature Selection for AI-Generated Text Detection Using Traditional Machine Learning"

REFS = {
    "prz": "K. Przystalski, J. K. Argasiński, I. Grabska-Gradzińska, and J. K. Ochab, “Stylometry recognizes human and LLM-generated texts in short samples,” *Expert Systems with Applications*, vol. 296, Art. no. 129001, 2026.",
    "elattar": "Y. El Attar, E. Dönmez, M. Maurer, and A. Falenska, “A systematic analysis of linguistic features in AI-generated English text detection across domains and models,” in *Findings of the Association for Computational Linguistics: IJCNLP-AACL 2026*, pp. 181–208, 2026.",
    "aityan": "S. K. Aityan, W. Claster, K. S. Emani, S. Rais, and T. Tran, “A lightweight approach to detection of AI-generated texts using stylometric features,” arXiv preprint arXiv:2511.21744v2, Nov. 2025, doi: 10.48550/arXiv.2511.21744.",
    "raid": "L. Dugan, A. Hwang, F. Trhlik, J. M. Ludan, A. Zhu, H. Xu, D. Ippolito, and C. Callison-Burch, “RAID: A shared benchmark for robust evaluation of machine-generated text detectors,” in *Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics (Volume 1: Long Papers)*, Bangkok, Thailand, Aug. 2024, pp. 12463–12492, doi: 10.18653/v1/2024.acl-long.674.",
    "kehk": "T. Kehkashan, R. A. Riaz, A. S. Al-Shamayleh, A. Akhunzada, N. Ali, M. Hamza, and F. Akbar, “AI-generated text detection: A comprehensive review of methods, datasets, and applications,” *Computer Science Review*, vol. 58, Art. no. 100793, 2025.",
    "mage": "Y. Li, Q. Li, L. Cui, W. Bi, Z. Wang, L. Wang, L. Yang, S. Shi, and Y. Zhang, “MAGE: Machine-generated text detection in the wild,” in *Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics (Volume 1: Long Papers)*, Bangkok, Thailand, Aug. 2024, pp. 36–53, doi: 10.18653/v1/2024.acl-long.3.",
    "magehf": "“yaful/MAGE” (dataset repository), Hugging Face. [Online]. Available: https://huggingface.co/datasets/yaful/MAGE",
    "vaswani": "A. Vaswani et al., “Attention is all you need,” in *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*, 2017, pp. 5998–6008.",
    "cortes": "C. Cortes and V. Vapnik, “Support-vector networks,” *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995, doi: 10.1007/BF00994018.",
    "breiman": "L. Breiman, “Random forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.",
    "sparck": "K. Spärck Jones, “A statistical interpretation of term specificity and its application in retrieval,” *Journal of Documentation*, vol. 28, no. 1, pp. 11–21, 1972, doi: 10.1108/eb026526.",
    "flesch": "R. Flesch, “A new readability yardstick,” *Journal of Applied Psychology*, vol. 32, no. 3, pp. 221–233, 1948.",
    "covington": "M. A. Covington and J. D. McFall, “Cutting the Gordian knot: The moving-average type–token ratio (MATTR),” *Journal of Quantitative Linguistics*, vol. 17, no. 2, pp. 94–100, 2010, doi: 10.1080/09296171003643098.",
    "fawcett": "T. Fawcett, “An introduction to ROC analysis,” *Pattern Recognition Letters*, vol. 27, no. 8, pp. 861–874, 2006, doi: 10.1016/j.patrec.2005.10.010.",
    "efron": "B. Efron, “Bootstrap methods: Another look at the jackknife,” *The Annals of Statistics*, vol. 7, no. 1, pp. 1–26, 1979.",
    "cohen": "J. Cohen, *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. Hillsdale, NJ, USA: Lawrence Erlbaum Associates, 1988.",
    "sklearn": "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.",
    "liblinear": "R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang, and C.-J. Lin, “LIBLINEAR: A library for large linear classification,” *Journal of Machine Learning Research*, vol. 9, pp. 1871–1874, 2008.",
    "spacy": "M. Honnibal, I. Montani, S. Van Landeghem, and A. Boyd, “spaCy: Industrial-strength natural language processing in Python,” Zenodo, 2020, doi: 10.5281/zenodo.1212303.",
    "textstat": "“textstat: Calculate statistics from text,” GitHub repository. [Online]. Available: https://github.com/textstat/textstat",
}

ABBR = [("AI", "Artificial Intelligence"), ("ARI", "Automated Readability Index"), ("AUC", "Area Under the Curve"),
        ("CI", "Confidence Interval"), ("FC", "Feature Configuration (FC1 to FC5)"), ("FN / FP", "False Negative / False Positive"),
        ("FPR", "False Positive Rate"), ("LLM", "Large Language Model"), ("LR", "Logistic Regression"),
        ("MAGE", "Machine-generated text detection in the wild (benchmark)"), ("MATTR", "Moving-Average Type-Token Ratio"),
        ("ML", "Machine Learning"), ("NLP", "Natural Language Processing"), ("POS", "Part of Speech"),
        ("RAID", "Robust AI Detection (benchmark)"), ("RF", "Random Forest"), ("ROC", "Receiver Operating Characteristic"),
        ("RQ", "Research Question"), ("SVM", "Support Vector Machine"), ("TF-IDF", "Term Frequency–Inverse Document Frequency"),
        ("TN / TP", "True Negative / True Positive"), ("TTR", "Type-Token Ratio"), ("UPOS", "Universal Part-of-Speech tag set")]


def prelims(abstract_paras):
    cover = [("center", ""), ("big", TITLE.upper()), ("center", ""), ("center", "**A PROJECT REPORT**"),
             ("center", "SUBMITTED IN PARTIAL FULFILMENT OF THE REQUIREMENTS FOR THE AWARD OF THE DEGREE OF"),
             ("center", "**[DEGREE NAME]**"), ("center", "IN"), ("center", "**[BRANCH / DISCIPLINE]**"), ("center", ""),
             ("center", "Submitted by"), ("center", "**[STUDENT NAME]  ([ROLL NUMBER])**"), ("center", ""),
             ("center", "Under the supervision of"), ("center", "**[SUPERVISOR NAME AND DESIGNATION]**"), ("center", ""),
             ("center", "**[DEPARTMENT NAME]**"), ("center", "**[UNIVERSITY / INSTITUTE NAME]**"),
             ("center", "[Institute address, city and PIN code]"), ("center", ""), ("center", "[MONTH, YEAR]")]
    pages = [
        ("CANDIDATE’S DECLARATION", [
            f"I, [STUDENT NAME] ([ROLL NUMBER]) of [DEGREE NAME], [BRANCH / DISCIPLINE], hereby declare that the project report titled “{TITLE}”, which is submitted by me to the [DEPARTMENT NAME], [UNIVERSITY / INSTITUTE NAME], in partial fulfilment of the requirement for the award of the degree of [DEGREE NAME], is original and has not been copied from any source without proper citation. This work has not previously formed the basis for the award of any degree, diploma, associateship, fellowship or other similar title or recognition.",
            "", "Place: [PLACE]", "Date: [DATE]", "", "[STUDENT NAME]", "[ROLL NUMBER]"]),
        ("CERTIFICATE", [
            f"I hereby certify that the project report titled “{TITLE}”, which is submitted by [STUDENT NAME] ([ROLL NUMBER]) of [DEGREE NAME], [BRANCH / DISCIPLINE], [DEPARTMENT NAME], [UNIVERSITY / INSTITUTE NAME], in partial fulfilment of the requirement for the award of the degree of [DEGREE NAME], is a record of the project work carried out by the student under my supervision. To the best of my knowledge, this work has not been submitted in part or in full for any degree or diploma to this university or elsewhere.",
            "", "Place: [PLACE]", "Date: [DATE]", "", "[SUPERVISOR NAME]", "SUPERVISOR"]),
        ("ACKNOWLEDGEMENT", [
            "I would like to express my sincere gratitude to my supervisor, [SUPERVISOR NAME], for the guidance, encouragement and constructive feedback given throughout this project. I also thank the faculty and staff of [DEPARTMENT NAME], [UNIVERSITY / INSTITUTE NAME], for providing the academic environment and resources needed to complete this work.",
            "I am grateful to the authors of the research papers, software libraries and public datasets on which this study builds, and to my family and friends for their continued support.",
            "", "[STUDENT NAME]", "[ROLL NUMBER]"]),
        ("ABSTRACT", abstract_paras),
    ]
    return dict(cover=cover, pages=pages, abbr=ABBR)


# =====================================================================================
def chapters_1_to_3():
    B = []
    A = B.append
    # ----------------------------------------------------------------------------- CH 1
    A(("h1", "Chapter 1 – Introduction"))
    A(("h2", "1.1 Overview of Artificial Intelligence and Natural Language Processing"))
    A(("p", "Artificial Intelligence (AI) is the branch of computer science that builds systems able to perform tasks that normally need human intelligence, such as recognising speech, translating languages or answering questions. Machine Learning (ML) is the part of AI in which a program does not follow hand-written rules but learns patterns from examples. Natural Language Processing (NLP) applies these ideas to human language. Typical NLP tasks include spam filtering, sentiment analysis, machine translation, summarisation and text classification."))
    A(("p", "In the last few years, NLP has been changed by large language models (LLMs). These are very large neural networks trained on huge text collections to predict the next word in a sentence, using the transformer architecture {cite:vaswani}. A model trained in this way can write essays, answer questions, summarise articles and continue a story, and the text it produces is often fluent enough to be mistaken for human writing {cite:kehk}."))
    A(("fig", "overview", "../../results/figures/fig_overview.png", "Overview of AI-generated text detection as a binary classification task: a text of unknown origin is converted into features and a trained classifier labels it as human-written or AI-generated.", 14.5))
    A(("h2", "1.2 Introduction to AI-Generated Text"))
    A(("p", "AI-generated text is text that has been produced, in whole or in large part, by a generative language model instead of a person. The writer of such a text types a short instruction (a prompt) and the model produces the rest. In this report, the term *human-written text* means text produced by a person without such assistance, and *AI-generated text* means text produced by an LLM. Partly edited or mixed texts are outside the scope of the study."))
    A(("p", "As {fig:overview} shows, detecting AI-generated text is usually treated as a binary classification problem. The detector receives a text, extracts some measurable properties from it and decides which of the two classes it belongs to. Reviews of the field describe many ways of doing this, from simple statistical measures to large neural networks and watermarking {cite:kehk}. This project concentrates on the simplest and most transparent end of that range: interpretable features and traditional classifiers."))
    A(("h2", "1.3 Motivation"))
    A(("h3", "1.3.1 Applications and Importance of AI-Generated Text Detection"))
    A(("p", "The ability to tell AI-generated text from human writing matters in several settings. Educational institutions want to know whether submitted work reflects a student’s own effort. Publishers and review platforms need to protect the authenticity of articles, reviews and scientific manuscripts. Researchers worry about the spread of automatically produced misinformation, spam and phishing {cite:raid}. A survey of the field also lists educational integrity, content authenticity, and legal and publishing workflows as important application areas {cite:kehk}."))
    A(("p", "For a beginner, there is a further reason to study this problem with *interpretable* features. A detector that reports “the text has very uniform sentence lengths and few commas” can be questioned and checked by a human reader, whereas a large neural network that returns only a probability cannot. El Attar et al. make the same point: interpretable linguistic features give a way to explain why a text looks machine-generated, particularly for non-expert users {cite:elattar}."))
    A(("h3", "1.3.2 Challenges in Detecting AI-Generated Text"))
    A(("p", "Detection is difficult for several reasons that are documented in the literature used in this project:"))
    A(("ul", [
        "**Generalisation.** Detectors that score very well on the data they were built for often fail on text from other domains or from unseen generators. The RAID benchmark showed this for twelve existing detectors {cite:raid}, and the review by Kehkashan et al. lists cross-domain generalisation as a persistent difficulty {cite:kehk}.",
        "**Improving generators.** Newer LLMs produce text that is closer to human writing, so features that worked on older models may stop working.",
        "**Dependence on text type.** Przystalski et al. obtained high accuracy on Wikipedia-style introductions but state that their conclusions apply to that text type only {cite:prz}.",
        "**Short texts and false alarms.** Short passages carry less evidence, and wrongly accusing a human author is a serious error, which is why false positives receive special attention in the review {cite:kehk} and in RAID’s evaluation at a fixed false-positive rate {cite:raid}.",
        "**Fragmented evidence about features.** El Attar et al. observe that findings about which linguistic features reveal AI text are scattered across different feature sets, models and domains {cite:elattar}."]))
    A(("h2", "1.4 Problem Definition"))
    A(("p", "Let each document *x* be a piece of English text and let *y* ∈ {0, 1} be its label, where 0 means human-written and 1 means AI-generated. A feature extractor φ converts *x* into a numerical vector φ(*x*), and a classifier *f* predicts the label from that vector. The problem addressed here is:"))
    A(("p", "*Given a labelled collection of human-written and AI-generated English texts, how well do different groups of interpretable linguistic and stylometric features, used alone and in combination, allow three traditional classifiers (Logistic Regression, Linear SVM and Random Forest) to predict y, when every comparison is run under the same experimental conditions?*"))
    A(("h2", "1.5 Scope of the Work"))
    A(("p", "The project is a controlled comparison and not an attempt to invent a new detector. Its boundaries are:"))
    A(("ul", [
        "**Included:** English text; a binary human versus AI decision; five feature configurations (lexical and stylometric, sentence length and punctuation, readability and part-of-speech, TF-IDF, and a combined set); three classifiers; exactly 15 experiments; evaluation with accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices.",
        "**Excluded:** transformers, BERT or RoBERTa, CNNs or RNNs, any neural or deep-learning classifier, and any LLM-based classification. LLMs appear only as the source of the AI-generated text and as a topic in Chapter 2.",
        "**Not claimed:** cross-domain or cross-generator generalisation. All 15 experiments train and test on data drawn from the same ten domains and the same family of generators. Per-domain accuracy is reported only as a descriptive breakdown of the fitted models (Section 5.7)."]))
    A(("h2", "1.6 Research Objectives"))
    A(("ol", [
        "**O1.** To investigate linguistic and stylometric characteristics that can distinguish human-written and AI-generated text.",
        "**O2.** To extract and compare different groups of interpretable textual features.",
        "**O3.** To evaluate Logistic Regression, Linear SVM and Random Forest using consistent experimental conditions.",
        "**O4.** To analyse the contribution of individual and combined feature groups to AI-generated text detection performance."]))
    A(("h2", "1.7 Research Questions"))
    A(("ol", [
        "**RQ1.** How effectively do different groups of linguistic and stylometric features distinguish human-written text from AI-generated text?",
        "**RQ2.** Which individual feature configuration provides the strongest classification performance?",
        "**RQ3.** Does combining multiple feature groups improve detection performance compared with using individual groups?",
        "**RQ4.** How do Logistic Regression, Linear SVM and Random Forest compare when trained and evaluated using the same feature configurations?"]))
    A(("p", "{table:align} shows how the objectives, research questions and experiments fit together, and where each is answered in the report."))
    A(("table", "align", "Alignment of objectives, research questions, experiments and report sections.",
       ["Objective", "Research question", "Experiments used", "Methodology", "Results / discussion"],
       [["O1 – characteristics that separate the two classes", "RQ1", "Descriptive analysis of the training split; experiments 1–9", "4.4", "5.3, 5.8; 6.2"],
        ["O2 – extract and compare feature groups", "RQ1, RQ2", "Experiments 1–12 (FC1–FC4)", "4.4, 4.5", "5.3–5.6; 6.2"],
        ["O3 – three classifiers, same conditions", "RQ4", "All 15 experiments", "4.5–4.7", "5.4–5.6; 6.1"],
        ["O4 – individual versus combined groups", "RQ2, RQ3", "Experiments 1–15 (FC5 against FC1–FC4)", "4.5", "5.8; 6.3"]],
       {"widths": [27, 13, 28, 14, 18]}))
    A(("h2", "1.8 Organisation of the Report"))
    A(("p", "Chapter 2 explains the background concepts: text generation by LLMs, stylometry, the three classifiers, TF-IDF and the evaluation metrics. Chapter 3 reviews the five main research papers, compares them and derives the research gap. Chapter 4 describes the dataset, preprocessing, features, experimental design and workflow. Chapter 5 reports the results of the 15 experiments. Chapter 6 discusses what the results mean and their limitations. Chapter 7 concludes the report and suggests future work. References follow Chapter 7."))

    # ----------------------------------------------------------------------------- CH 2
    A(("h1", "Chapter 2 – Background"))
    A(("h2", "2.1 Natural Language Processing"))
    A(("p", "Computers work with numbers, so every NLP system must turn text into numbers first. Two steps are common: *tokenisation*, which splits text into words or sub-word units, and *feature extraction*, which computes numerical values from the tokens. Classical NLP pipelines often add linguistic analysis such as sentence splitting, part-of-speech (POS) tagging and dependency parsing. This project uses the spaCy library for these steps {cite:spacy}."))
    A(("h2", "2.2 Human-Written and AI-Generated Text"))
    A(("p", "A person writes with a purpose, personal vocabulary and habits, and a changing level of attention, which together produce variation from sentence to sentence. An LLM chooses each word from a probability distribution learned from training text, and the way the next word is chosen (for example greedy choice or random sampling) affects the style of the result. RAID shows that detector performance changes with sampling strategy and with a repetition penalty, which confirms that the decoding settings leave measurable traces {cite:raid}."))
    A(("fig", "humanai", "../../results/figures/fig_human_vs_ai.png", "Comparison of human-written and AI-generated text. The five aspects in the centre are the properties measured in this study. The figure lists what is compared; the direction of each difference is determined from data in Chapter 5.", 13.5))
    A(("p", "{fig:humanai} summarises how the two kinds of text are produced and which aspects are compared. It is not a claim that AI text is always more uniform or more complex than human text. Chapter 5 shows that, in the data used here, individual differences are small and the direction is not always the expected one."))
    A(("h2", "2.3 How Large Language Models Generate Text"))
    A(("p", "An LLM is trained to estimate the probability of the next token given all earlier tokens. At generation time it repeats a simple loop, shown in {fig:generation}: it reads the context, computes a probability for every possible next token, picks one token, appends it to the context and repeats. Most modern LLMs are based on the transformer architecture and its attention mechanism {cite:vaswani}. Because each token is chosen to fit the preceding context, generated text tends to be locally fluent, but its statistical profile (word choice, sentence rhythm, punctuation) can still differ from that of human writers. This difference is what stylometric features try to measure."))
    A(("fig", "generation", "../../results/figures/fig_generation.png", "Autoregressive text generation by a language model. Each chosen token is appended to the context and the loop repeats until the text is complete.", 14.5))
    A(("h2", "2.4 Stylometry and Linguistic Analysis"))
    A(("p", "Stylometry is the quantitative study of writing style. It was developed for authorship attribution, the task of deciding who wrote a disputed text, and relies on measurable habits such as vocabulary richness, sentence length and punctuation use {cite:prz}. The same idea can be applied to ask whether a text was written by a person or by a model. Przystalski et al. show that stylometric features can separate human and LLM text even in samples as short as ten sentences, at least for a well-defined text type {cite:prz}. Kehkashan et al. describe stylometric analysis as using features such as sentence-length variation, punctuation patterns and lexical diversity, and note that measures like type-token ratio are less dependent on topic {cite:kehk}."))
    A(("h2", "2.5 Linguistic and Stylometric Features"))
    A(("p", "A feature is a number that describes some property of a text. The features used in this study fall into four groups, summarised with examples in {table:featgroups}. The first three groups are small sets of interpretable measures computed directly from the text. The fourth, TF-IDF, describes which words and word pairs occur."))
    A(("table", "featgroups", "Groups of features used in this project, with examples and what each group is meant to capture.",
       ["Group", "Examples", "What it describes"],
       [["FC1 – Lexical and stylometric", "Type-token ratio, moving-average TTR, Yule’s K, hapax legomena ratio, word entropy, stop-word ratio", "Richness and diversity of vocabulary; general word-usage habits"],
        ["FC2 – Sentence length and punctuation", "Mean and variation of sentence length, mean word length, commas / periods / quotes per word", "Rhythm of sentences and punctuation habits"],
        ["FC3 – Readability and POS", "Flesch Reading Ease, Flesch-Kincaid grade, proportion of nouns / verbs / adverbs, mean dependency distance", "Reading difficulty and grammatical mix"],
        ["FC4 – TF-IDF", "Weighted counts of words and two-word phrases", "Which content and function words appear"],
        ["FC5 – Combined", "FC1 + FC2 + FC3 + FC4", "All of the above together"]],
       {"widths": [24, 44, 32]}))
    A(("p", "As a simple example of a lexical feature, the type-token ratio (TTR) divides the number of different words (types) by the total number of words (tokens). The sentence “the cat saw the dog” has four types and five tokens, so its TTR is 0.8. TTR depends strongly on text length, so Chapter 4 also uses length-robust variants such as the moving-average TTR (MATTR) {cite:covington}. Readability formulas combine sentence length and word length into a single score; the best-known example is the Flesch Reading Ease score {cite:flesch}."))
    A(("h2", "2.6 Traditional Machine Learning for Text Classification"))
    A(("p", "In supervised classification, a model is shown many examples with known labels and learns a rule that it can apply to new examples. {fig:mlflow} shows the usual workflow. The labelled data are split into a training part, which is used to fit the model, and a test part, which is kept aside to measure how well the model works on unseen texts. Traditional classifiers work on a numerical feature vector for each text. They are fast, need little data compared with neural networks, and can often be inspected. The review by Kehkashan et al. lists SVMs, Random Forests and logistic regression as the standard traditional classifiers for this task {cite:kehk}."))
    A(("fig", "mlflow", "../../results/figures/fig_ml_workflow.png", "Supervised machine-learning classification workflow used in this study.", 14.5))
    A(("h2", "2.7 Logistic Regression"))
    A(("p", "Logistic Regression (LR) is a linear model. It computes a weighted sum of the features and passes it through the logistic (sigmoid) function to get a probability between 0 and 1, as in {eq:lr}. The weights are learned by minimising the log-loss with a penalty on large weights ({eq:lrloss}); *C* controls the strength of the penalty. Each weight shows how strongly a feature pushes the prediction towards the AI class, which makes LR easy to interpret."))
    A(("eq", "lr", "P(y = 1 | x) = 1 / (1 + e^{−(w·x + b)})"))
    A(("eq", "lrloss", "min_{w,b}  ½‖w‖² + C Σ_{i} log(1 + exp(−ỹ_{i}(w·x_{i} + b))),   ỹ_{i} ∈ {−1, +1}"))
    A(("h2", "2.8 Linear Support Vector Machine"))
    A(("p", "A support vector machine looks for the separating boundary that leaves the widest margin between the two classes {cite:cortes}. A *linear* SVM keeps this boundary a straight line (a hyperplane in many dimensions). The implementation used here, scikit-learn’s LinearSVC {cite:sklearn}, is based on LIBLINEAR {cite:liblinear} and minimises the objective in {eq:svm} with the squared hinge loss. Like LR, it is a linear model, and it handles high-dimensional sparse data such as TF-IDF well. It does not produce probabilities directly, so its ROC-AUC is computed from the signed distance to the boundary."))
    A(("eq", "svm", "min_{w,b}  ½‖w‖² + C Σ_{i} max(0, 1 − ỹ_{i}(w·x_{i} + b))²"))
    A(("h2", "2.9 Random Forest"))
    A(("p", "A Random Forest builds many decision trees, each trained on a random sample of the training data and using a random subset of features at each split, and predicts by majority vote ({eq:rf}) {cite:breiman}. A decision tree splits the data with yes/no questions on feature values, for example “is the mean sentence length above 19?”. Trees can capture non-linear relationships and interactions between features without any scaling of the inputs, because they compare each feature only with thresholds. Splits are chosen to reduce the Gini impurity ({eq:gini}), where p_{k} is the share of class k in a node."))
    A(("eq", "rf", "ŷ = majority vote { h_{1}(x), h_{2}(x), …, h_{T}(x) }"))
    A(("eq", "gini", "G = 1 − Σ_{k} p_{k}²"))
    A(("table", "clfcompare", "Comparison of the three classifiers used in this study.",
       ["Property", "Logistic Regression", "Linear SVM", "Random Forest"],
       [["Model type", "Linear, probabilistic", "Linear, margin-based", "Ensemble of decision trees"],
        ["Decision boundary", "Hyperplane", "Hyperplane (maximum margin)", "Axis-aligned, non-linear"],
        ["Needs feature scaling", "Yes", "Yes", "No"],
        ["Handles feature interactions", "Only if added manually", "Only if added manually", "Yes, automatically"],
        ["Output used for ROC-AUC", "Predicted probability", "Signed distance to boundary", "Averaged tree probability"],
        ["Interpretability", "Weights per feature", "Weights per feature", "Feature importances"],
        ["Main setting used here", "C = 1 (library default)", "C = 1 (library default)", "200 trees"]],
       {"widths": [24, 25, 25, 26]}))
    A(("p", "{table:clfcompare} compares the three classifiers. These three were chosen because they cover linear and non-linear decision rules and because earlier studies used them or close relatives on stylometric and linguistic features {cite:elattar,aityan,prz}."))
    A(("h2", "2.10 Text Preprocessing and Feature Extraction"))
    A(("p", "Preprocessing prepares raw text for analysis. Typical steps are cleaning, tokenisation, sentence splitting and normalisation (for example converting to lower case). In stylometry, preprocessing must be chosen with care, because some of the signal sits in exactly the details that normal NLP removes: capital letters, punctuation and function words. For this reason the project keeps the original wording and applies only whitespace normalisation before extracting features (Section 4.3). A second principle is that any step that *learns* something from the data, such as computing a mean for scaling or a vocabulary for TF-IDF, must learn it from the training data only. Otherwise information from the test set leaks into the model and the results look better than they really are."))
    A(("h2", "2.11 TF-IDF"))
    A(("p", "Term Frequency–Inverse Document Frequency (TF-IDF) represents a document by weighted word counts {cite:sparck}. A word receives a high weight if it occurs often in the document (term frequency) but in few documents of the collection (inverse document frequency). Common words such as “the” therefore receive low weights. The version implemented in scikit-learn {cite:sklearn} and used here is given in {eq:tfidf}, where tf is the count of term *t* in document *d*, *n* is the number of training documents and df(*t*) is the number of training documents containing *t*. Each document vector is then scaled to unit length. TF-IDF is not a purely stylistic feature set, because it also reflects topic and vocabulary, which is why it is used here as a content-based comparison point for the style features."))
    A(("eq", "tfidf", "tf-idf(t, d) = (1 + log tf(t, d)) × ( log[(1 + n) / (1 + df(t))] + 1 )"))
    A(("h2", "2.12 Evaluation Metrics"))
    A(("p", "A confusion matrix ({fig:layouts}a) counts the four possible outcomes of a binary decision. In this report the AI class is the *positive* class, so a true positive (TP) is an AI text correctly detected and a false positive (FP) is a human text wrongly flagged as AI. The metrics derived from these counts are listed in {table:metrics}. The ROC curve ({fig:layouts}b) plots the true positive rate against the false positive rate over all decision thresholds, and the area under it (ROC-AUC) summarises ranking quality without fixing a threshold {cite:fawcett}."))
    A(("table", "metrics", "Evaluation metrics used in this study (TP, TN, FP, FN as defined in the confusion matrix).",
       ["Metric", "Formula", "Meaning"],
       [["Accuracy", "(TP + TN) / (TP + TN + FP + FN)", "Share of all texts classified correctly"],
        ["Precision", "TP / (TP + FP)", "Of the texts flagged as AI, the share that really are AI"],
        ["Recall", "TP / (TP + FN)", "Of the real AI texts, the share that are detected"],
        ["F1-score", "2 · Precision · Recall / (Precision + Recall)", "Balance of precision and recall"],
        ["False positive rate", "FP / (FP + TN)", "Share of human texts wrongly flagged as AI"],
        ["ROC-AUC", "Area under the TPR-versus-FPR curve", "Probability that a random AI text is ranked above a random human text"]],
       {"widths": [20, 38, 42]}))
    A(("fig", "layouts", "../../results/figures/fig_layouts.png", "(a) Layout of a binary confusion matrix; the AI class is the positive class. (b) Schematic layout of a ROC plot; the curves only show how to read the plot and are not experimental results.", 15))

    # ----------------------------------------------------------------------------- CH 3
    A(("h1", "Chapter 3 – Literature Review"))
    A(("p", "This chapter reviews the five research papers that form the basis of the project. They are discussed by theme, compared in {table:litcompare}, and used to derive the research gap in Section 3.7. {table:pubtype} records the publication type of each source, because the evidence they provide does not have equal weight."))
    A(("table", "pubtype", "Publication type of the five primary sources.",
       ["Reference", "Source", "Type"],
       [["{cite:prz}", "Przystalski et al., *Expert Systems with Applications*, 2026", "Peer-reviewed journal article"],
        ["{cite:elattar}", "El Attar et al., Findings of IJCNLP-AACL 2026", "Peer-reviewed conference (Findings) paper"],
        ["{cite:aityan}", "Aityan et al., arXiv:2511.21744", "Preprint (not peer-reviewed)"],
        ["{cite:raid}", "Dugan et al., ACL 2024 (Long Papers)", "Peer-reviewed conference paper"],
        ["{cite:kehk}", "Kehkashan et al., *Computer Science Review*, 2025", "Peer-reviewed review article"]],
       {"widths": [14, 56, 30]}))
    A(("h2", "3.1 Surveys and Taxonomies of AI-Generated Text Detection"))
    A(("p", "Kehkashan et al. review detection methods, datasets, metrics and applications {cite:kehk}. They group methods into statistical approaches (for example perplexity-based measures), stylometric analysis, traditional machine-learning classifiers, neural classifiers and watermarking, and they note that traditional classifiers need substantial domain expertise for feature selection and may struggle with increasingly human-like text. Their conclusion is that detection remains feasible but needs combined approaches, domain-specific customisation and attention to false positives and fairness. Their dataset section also warns that dataset statistics are compiled from several sources and are approximate. The review gives this project its taxonomy and background, but, as a survey, it does not itself run feature-group experiments."))
    A(("h2", "3.2 Lightweight Stylometric Detection Methods"))
    A(("p", "Two papers show that small interpretable feature sets can work. Aityan et al. propose NEULIF, which extracts about 68 stylometric and readability features with spaCy and TextDescriptives and classifies them with a compact 1D CNN or a Random Forest {cite:aityan}. On a balanced sample of 20,000 essays from a Kaggle “AI vs Human Text” corpus (split 80/10/10 with stratification) they report about 97% accuracy for the CNN and 95% for the Random Forest, in-domain only. The paper is a preprint, its feature groups are pooled rather than compared, and its description of the Random Forest input is not fully consistent (it mentions a TF-IDF sparse matrix in one place and TextDescriptives features elsewhere). Only the Random Forest part is relevant to this project, since neural classifiers are excluded."))
    A(("p", "Przystalski et al. build a Wikipedia-based benchmark of ten-sentence texts, with human summaries and texts from GPT-3.5, GPT-4, LLaMa 2 and 3, Orca and Falcon, and classify them with decision trees and LightGBM using StyloMetrix and n-gram frequency features {cite:prz}. Binary accuracy ranges from 0.79 to 1.0, with the GPT-4 against Wikipedia case reaching up to 0.98, and SHAP analysis shows features of encyclopaedic style, overused words and more standardised grammar in LLM text. The authors state that results refer to one text type and one language and that the more complex LLMs were harder to separate. This paper supports the use of interpretable features on short texts but does not use LR, SVM or RF."))
    A(("h2", "3.3 Linguistic Features Across Domains and Models"))
    A(("p", "El Attar et al. present the most systematic analysis relevant to this project {cite:elattar}. They update the MAGE benchmark {cite:mage} to 30 LLMs and 10 text domains, restrict it to continuation prompts, extract 284 interpretable features in 11 areas (including lexical richness, POS, readability, surface and dependency features), and train a linear SVM with balanced class weights. They find that linguistic features alone can reliably separate human and AI text, that many previously proposed indicators depend on the model or domain, and that lexical richness is the most consistently informative area. They study feature areas through leave-one-out ablation (all areas except one) and cumulative removal. Their limitations include English-only data, no coverage of the newest models and no study of prompt variation."))
    A(("h2", "3.4 Benchmarks, Robustness and Evaluation Practices"))
    A(("p", "RAID is a large benchmark with more than 6 million generations from 11 generators across 8 domains, 4 decoding strategies and 11 adversarial attacks {cite:raid}. The authors evaluate 12 existing detectors (8 open and 4 closed source) and find that detectors are easily fooled by adversarial attacks, changes in sampling strategy, repetition penalties and unseen generators or domains. They stress reporting accuracy at a fixed false-positive rate (5%) and keep 10% of the data as a hidden test set. RAID does not propose a feature-based method, but it justifies two design choices in this project: train and test splits are kept strictly separate, and no claim of robustness is made beyond the tested setting. RAID’s authors also describe MAGE as the most similar earlier resource, with about 447,000 generations from 7 model families across 10 domains {cite:raid}."))
    A(("h2", "3.5 Comparative Summary of Reviewed Studies"))
    A(("table", "litcompare", "Comparative summary of the five reviewed studies.",
       ["Paper", "Dataset", "Features / methods", "Models", "Main findings", "Limitations", "Relevance to this project"],
       [["{cite:prz}", "Own Wikipedia-based benchmark; 10-sentence texts; 6 LLMs plus summarisers", "StyloMetrix and n-gram frequency features; SHAP", "Decision tree, LightGBM", "Binary accuracy 0.79–1.0; up to 0.98 for GPT-4 vs Wikipedia", "One text type; English only; no tuning", "Interpretable features work on short text; shows text-type dependence"],
        ["{cite:elattar}", "Updated MAGE: 10 domains, 30 LLMs, continuation prompts", "284 features in 11 areas; ablation by area", "Linear SVM (balanced weights)", "Linguistic features alone detect AI text; lexical richness most robust", "English only; newest LLMs missing; prompts not varied", "Closest prior work; this study partly confirms its finding with other classifiers"],
        ["{cite:aityan}", "Kaggle AI vs Human (about 500k essays); 20k balanced sample", "About 68 spaCy / TextDescriptives features (pooled)", "1D CNN, Random Forest", "CNN about 97%, RF about 95% accuracy (in-domain)", "Preprint; in-domain only; groups not compared; neural model", "Supports RF on style and readability features"],
        ["{cite:raid}", "RAID: 6M+ generations, 8 domains, 11 generators, 11 attacks", "Benchmark; evaluates existing detectors", "12 existing detectors", "Detectors fail on unseen models, decoding changes and attacks", "No feature method; benchmark ages", "Evaluation discipline; limits what can be claimed"],
        ["{cite:kehk}", "Survey of datasets (for example HC3, ArguGPT)", "Taxonomy of statistical, stylometric, ML, neural and watermark methods", "Not applicable", "Detection feasible but needs combined approaches and domain customisation", "Dataset figures approximate", "Background and taxonomy"]],
       {"widths": [8, 15, 16, 12, 17, 15, 17]}))
    A(("h2", "3.6 Comparative Insights Across Studies"))
    A(("ul", [
        "**Interpretable features are effective, but results depend on data.** All three feature-based papers report strong results {cite:prz,elattar,aityan}, yet two of them explicitly state that conclusions may not transfer across text types or domains {cite:prz,elattar}, and RAID shows that this concern is justified for detectors in general {cite:raid}.",
        "**Reported scores are not comparable across papers.** The studies use different datasets (Wikipedia summaries, MAGE, Kaggle essays), different splits and different metrics, so a 95% accuracy on one dataset says little about performance on another.",
        "**Lexical richness is a recurring signal.** It is the most robust area in El Attar et al. {cite:elattar}, and type-token measures are described as less topic-dependent in the review {cite:kehk}.",
        "**Feature groups have mostly been studied inside one classifier or one pooled set.** El Attar et al. use a single linear SVM and remove areas from a large set {cite:elattar}; Aityan et al. pool all features {cite:aityan}; Przystalski et al. use tree models {cite:prz}."]))
    A(("h2", "3.7 Identified Research Gap"))
    A(("p", "It would be wrong to say that linguistic features, feature importance or domain effects for AI-text detection are unexplored: all of them appear in the reviewed papers. The gap defended here is narrower. {table:gap} records, for each paper, what it covers on the aspects that matter for this project. Entries are based on my reading of the papers; “not found” means that I did not find the aspect in the paper, not that it was proved absent from the literature."))
    A(("table", "gap", "What the reviewed papers cover on the aspects examined in this project.",
       ["Aspect", "{cite:prz}", "{cite:elattar}", "{cite:aityan}", "This study"],
       [["Interpretable linguistic / stylometric features", "Yes", "Yes (284)", "Yes (about 68)", "Yes (63)"],
        ["Feature-group importance analysed", "SHAP on features", "Leave-one-out and cumulative ablation", "Not found", "Single-group training and combination"],
        ["Each feature group used alone as the only input", "Not found", "Not found (removal studied instead)", "Not found", "Yes (FC1, FC2, FC3)"],
        ["Logistic Regression, Linear SVM and Random Forest under the same setup", "No (tree models)", "No (linear SVM only)", "No (RF and CNN)", "Yes (15 experiments)"],
        ["TF-IDF compared with style-feature groups", "Not found", "Not found", "Unclear", "Yes (FC4, FC5)"],
        ["Cross-domain or cross-model testing", "Limited (one text type)", "Yes", "No (in-domain)", "No (in-domain only)"]],
       {"widths": [30, 15, 22, 14, 19]}))
    A(("p", "Based on this reading, the project addresses the following gap: **a controlled comparison of interpretable feature groups, used individually and in combination, across three traditional classifiers under identical conditions, with TF-IDF included as a content-based reference.** The work is partly confirmatory, because El Attar et al. already report that lexical richness is informative and that linguistic features work with a linear SVM {cite:elattar}. It adds a view in which each group is the only input, and in which non-linear (Random Forest) and linear (LR, SVM) learners are compared. Two points need further verification beyond the five papers: whether other studies have already compared TF-IDF with style-feature groups, and whether other work has compared these three classifiers on the same feature groups. This report makes no claim about those points."))
    A(("h2", "3.8 Motivation for the Proposed Study"))
    A(("p", "The reviewed work motivates the study in three ways. First, simple interpretable features give strong results in several papers, so a careful beginner-level comparison is meaningful. Second, because their findings come from different datasets and classifiers, it is unclear how much a feature group’s apparent value depends on the classifier used. Third, practitioners and students benefit from knowing which cheap feature groups carry the most information and whether combining them is worth the added complexity. The project therefore keeps the dataset, split, preprocessing and evaluation fixed, and varies only the feature configuration and the classifier."))
    return B
