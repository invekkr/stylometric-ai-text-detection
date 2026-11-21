# Research Papers and References

This directory contains the PDF reference materials accompanying the minor project.

> **Important Distinction:** These PDFs are **literature references** (plus one academic report formatting template). Our codebase implements **only** the 15 traditional machine-learning experiments (Logistic Regression, Linear SVM, Random Forest across `FC1`–`FC5`) described in [`src/models/run_experiments.py`](../../src/models/run_experiments.py). It does **not** implement CNNs, LightGBM, BERT, RoBERTa, or other deep-learning architectures mentioned in the literature. Never present published paper accuracies as our experimental results.

---

## Primary Research Papers (5)

### 1. Przystalski et al. (2026)
- **File:** [`Przystalski_2026_Stylometry_Short_Samples.pdf`](Przystalski_2026_Stylometry_Short_Samples.pdf) *(originally `1-s2.0-S0957417425026181-main.pdf`)*
- **Title:** *Stylometry recognizes human and LLM-generated texts in short samples*
- **Publication:** *Expert Systems with Applications*, vol. 296, Art. no. 129001, 2026
- **Research Contribution:** Evaluates StyloMetrix and n-gram frequency features with decision trees and LightGBM on 10-sentence Wikipedia-style texts across 6 LLMs, using SHAP to interpret grammatical and stylistic cues.
- **Relevance & Methodology Supported:** Demonstrates that interpretable stylometric features can distinguish human and LLM text even in short passages, while highlighting dependence on text type. Supports our decision to study stylometry on short-to-medium passages (`>= 30` words).

### 2. El Attar et al. (2026)
- **File:** [`El_Attar_2026_Linguistic_Features_Analysis.pdf`](El_Attar_2026_Linguistic_Features_Analysis.pdf) *(originally `2026.findings-aacl.10.pdf`)*
- **Title:** *A systematic analysis of linguistic features in AI-generated English text detection across domains and models*
- **Publication:** *Findings of the Association for Computational Linguistics: IJCNLP-AACL 2026*, pp. 181–208, 2026
- **Research Contribution:** Extends MAGE to 30 LLMs across 10 domains using continuation prompts, extracts 284 linguistic features in 11 areas, and evaluates them with a Linear SVM (including leave-one-out / cumulative area removal and appendix lexical-richness tests).
- **Relevance & Methodology Supported:** Closest prior work to our study. Directly motivates our use of MAGE, filtering to **continuation prompts**, including **Linear SVM**, and testing **lexical richness (`FC1`)** as a dedicated configuration. *(Note: the audit corrected an earlier report table that overlooked El Attar et al.'s Appendix C.4 lexical-richness-only test.)*

### 3. Aityan et al. (2025, Preprint)
- **File:** [`Aityan_2025_Lightweight_Stylometric_Detection.pdf`](Aityan_2025_Lightweight_Stylometric_Detection.pdf) *(originally `2511.21744v2.pdf`)*
- **Title:** *A lightweight approach to detection of AI-generated texts using stylometric features*
- **Publication:** arXiv preprint `arXiv:2511.21744v2`, Nov. 2025
- **Research Contribution:** Extracts ~68 stylometric and readability features using `spaCy` and `TextDescriptives` on a 20,000-essay Kaggle sample, evaluating a 1D CNN and a Random Forest classifier.
- **Relevance & Methodology Supported:** Supports using `spaCy`-derived stylometric and readability features with **Random Forest** as a lightweight traditional ML approach (only the Random Forest component is relevant to our non-neural scope).

### 4. Dugan et al. (2024) — RAID Benchmark
- **File:** [`Dugan_2024_RAID_Benchmark.pdf`](Dugan_2024_RAID_Benchmark.pdf) *(originally `2024.acl-long.674.pdf`)*
- **Title:** *RAID: A shared benchmark for robust evaluation of machine-generated text detectors*
- **Publication:** *Proc. 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024, Long Papers)*, pp. 12463–12492
- **Research Contribution:** Introduces a 6M+ generation benchmark across 8 domains, 11 generators, 4 decoding strategies, and 11 adversarial attacks, showing detector fragility under distribution shift and advocating fixed low false-positive-rate evaluation (5% FPR).
- **Relevance & Methodology Supported:** Motivates strict train/test separation, candid reporting of false-positive rates (`9.65%` for `FC5_RF`), and avoiding unsubstantiated cross-domain or adversarial robustness claims.

### 5. Kehkashan et al. (2025)
- **File:** [`Kehkashan_2025_AI_Text_Detection_Review.pdf`](Kehkashan_2025_AI_Text_Detection_Review.pdf) *(originally `1-s2.0-S1574013725000693-main.pdf`)*
- **Title:** *AI-generated text detection: A comprehensive review of methods, datasets, and applications*
- **Publication:** *Computer Science Review*, vol. 58, Art. no. 100793, 2025
- **Research Contribution:** Surveys statistical, stylometric, traditional ML, neural, and watermarking detectors, datasets, evaluation challenges, and practical risks of false positives.
- **Relevance & Methodology Supported:** Provides the background taxonomy, motivation for interpretable features and traditional classifiers (LR, SVM, RF), and framing of false-alarm risks.

---

## Formatting Reference Document (Not an AI-Text Detection Paper)

### 6. Reference Minor Project Report Template
- **File:** [`Reference_Report_Format_Sujyoti_Jha.pdf`](Reference_Report_Format_Sujyoti_Jha.pdf) *(originally `24afi09_MinorResearchReport.pdf`)*
- **Note:** An unrelated cybersecurity minor-project report (*"Adversarial Attacks and Defences on Machine Learning Models for Cybersecurity Applications"* by Sujyoti Jha) included in the original archive solely as a structural and formatting guide for the 7-chapter academic report layout. None of its domain content, datasets, or results are used.

---

## Primary Dataset Reference (External)
- **MAGE Paper:** Y. Li et al., *"MAGE: Machine-generated text detection in the wild,"* ACL 2024, pp. 36–53.
- **Dataset Repository:** <https://huggingface.co/datasets/yaful/MAGE>
