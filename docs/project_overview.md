# Project Overview

## Title
**A Comparative Study of Stylometric and Linguistic Feature Configurations for AI-Generated Text Detection Using Traditional Machine Learning**

## Problem Statement
Modern Large Language Models (LLMs) generate fluent English text across essays, news, question answering, reviews, and creative writing. Detecting whether a given passage is **human-written** (`0`) or **AI-generated** (`1`) is important for academic integrity, publishing workflows, and misinformation analysis.

While large neural detectors (such as fine-tuned transformers) act as black boxes, **interpretable stylometric and linguistic features** paired with **traditional machine-learning classifiers** allow researchers and students to inspect *why* a text is flagged, train in seconds on a standard CPU, and test controlled hypotheses about which properties of language distinguish human from machine writing.

## Research Scope
- **Included:** English text binary classification (`0 = Human`, `1 = AI-generated`), 5 feature configurations (`FC1`–`FC5`), 3 traditional classifiers (`Logistic Regression`, `Linear SVM`, `Random Forest`), yielding **15 controlled experiments** on a balanced sample of the **MAGE** dataset (12,000 train / 4,000 test across 10 domains and 27 generators).
- **Excluded from core implementation:** Deep learning, CNNs, RNNs, BERT/RoBERTa, or LLM-based classifiers.
- **Not claimed:** Cross-domain or cross-generator generalization (all models are trained and tested in-domain across the same 10 domains), nor 5% FPR threshold calibration (all metrics use default classifier thresholds).

## Research Objectives & Questions

| Objective | Research Question | How Addressed |
|---|---|---|
| **O1:** Investigate linguistic & stylometric characteristics separating human and AI text | **RQ1:** How effectively do different feature groups distinguish human vs. AI text? | Training-split Cohen's *d* effect sizes + Experiments 1–9 (`FC1`–`FC3`) |
| **O2:** Extract and compare interpretable textual feature groups | **RQ2:** Which individual feature configuration performs best? | Experiments 1–12 comparing `FC1`, `FC2`, `FC3`, and `FC4` |
| **O3:** Evaluate LR, Linear SVM, and Random Forest under identical conditions | **RQ4:** How do the three classifiers compare on the same features? | All 15 experiments + exact McNemar paired tests |
| **O4:** Analyze individual vs. combined feature contributions | **RQ3:** Does combining feature groups improve performance over single groups? | Experiments 13–15 (`FC5`) vs. `FC1`–`FC4` |
