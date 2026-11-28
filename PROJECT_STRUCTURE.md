# Project Structure & File Relocation Guide

## Repository Layout

```text
AI-Generated-Text-Detection/
│
├── README.md                                  # Main GitHub overview, setup, execution, and results
├── PROJECT_STRUCTURE.md                       # This structure & file-relocation map
├── requirements.txt                           # Python dependencies
├── .gitignore                                 # Ignores caches, venvs, raw MAGE CSVs, archives, OS files
│
├── data/
│   ├── README.md                              # Dataset documentation, label mapping, sampling & PKL schema
│   ├── raw/
│   │   └── README.md                          # Instructions to download raw MAGE CSVs (omitted due to size)
│   ├── sampled/
│   │   ├── train/sample_train.csv             # 12,000 balanced training texts (16.0 MB)
│   │   └── test/sample_test.csv               # 4,000 balanced test texts (5.3 MB)
│   ├── processed/
│   │   ├── features_train.pkl                 # Training texts + 63 extracted features (22.4 MB)
│   │   └── features_test.pkl                  # Test texts + 63 extracted features (7.5 MB)
│   └── metadata/
│       ├── dataset_stats.json                 # Filtering & sampling summary counts
│       └── feature_groups.json                # Exact feature names for FC1, FC2, FC3
│
├── src/
│   ├── README.md                              # Source module overview and execution order
│   ├── __init__.py
│   ├── config.py                              # Centralized pathlib paths & fixed hyperparameters
│   ├── data/
│   │   ├── __init__.py
│   │   └── prepare_data.py                    # Raw MAGE loading, relabeling, filtering, sampling
│   ├── features/
│   │   ├── __init__.py
│   │   └── extract_features.py                # Per-document extraction of 63 dense features
│   ├── models/
│   │   ├── __init__.py
│   │   ├── run_experiments.py                 # Centralized runner for 15 primary experiments (5 x 3)
│   │   └── run_xgboost_experiments.py         # Runner for 5 additional XGBoost experiments (FC1-FC5)
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── paired_tests.py                    # 33 exact McNemar paired tests
│   │   └── make_figures.py                    # Generates all 21 conceptual & result figures
│   └── utils/
│       ├── __init__.py
│       └── path_setup.py                      # Path resolution helper
│
├── scripts/
│   ├── run_preprocessing.py                   # CLI wrapper -> src.data.prepare_data
│   ├── run_feature_extraction.py              # CLI wrapper -> src.features.extract_features
│   ├── run_experiments.py                     # CLI wrapper -> src.models.run_experiments
│   ├── run_xgboost.py                         # CLI wrapper -> src.models.run_xgboost_experiments
│   └── run_evaluation.py                      # CLI wrapper -> src.evaluation (tests & figures)
│
├── experiments/
│   ├── README.md                              # Complete 15 primary + 5 XGBoost experiment matrix
│   ├── FC1_lexical_stylometric/README.md      # Experiments 1-3 (LR, SVM, RF on 14 features)
│   ├── FC2_sentence_punctuation/README.md     # Experiments 4-6 (LR, SVM, RF on 22 features)
│   ├── FC3_readability_pos/README.md          # Experiments 7-9 (LR, SVM, RF on 27 features)
│   ├── FC4_tfidf/README.md                    # Experiments 10-12 (LR, SVM, RF on 10,000 TF-IDF terms)
│   ├── FC5_combined/README.md                 # Experiments 13-15 (LR, SVM, RF on 10,063 combined features)
│   └── additional_xgboost/README.md           # Additional experiments X1-X5 (XGBoost across FC1-FC5)
│
├── results/
│   ├── README.md                              # Result inventory, generators & report cross-reference
│   ├── experiment_metrics/
│   │   ├── results_15_experiments.csv         # Primary 15-experiment metrics + CIs + confusion counts
│   │   ├── results_xgboost_experiments.csv    # Additional 5 XGBoost metrics + McNemar vs LR/SVM/RF
│   │   └── xgboost_sensitivity_excluding_prefix_overlap.csv
│   ├── predictions/
│   │   ├── test_predictions.csv               # Test predictions for 15 primary models + domain/label
│   │   └── test_predictions_xgboost.csv       # Test predictions & probabilities for 5 XGBoost models
│   ├── confusion_matrices/
│   │   ├── confusion_matrices.json            # 2x2 confusion matrices for 15 primary models
│   │   └── confusion_matrices_xgboost.json    # 2x2 confusion matrices for 5 XGBoost models
│   ├── roc_curves/
│   │   └── roc_points.json                    # Downsampled ROC curves for all 15 primary models
│   ├── feature_analysis/
│   │   ├── feature_effect_sizes_train.csv     # Training-split Cohen's d for 63 dense features
│   │   └── model_interpretation.json          # LR coefficients & RF feature importances
│   ├── domain_analysis/
│   │   └── per_domain_accuracy.csv            # Per-domain accuracy across 10 MAGE domains
│   ├── statistical_tests/
│   │   └── mcnemar_tests.csv                  # 33 exact McNemar paired tests
│   └── figures/                               # 21 core PNGs + fig_xgboost_classifier_comparison.png
│
├── logs/
│   ├── run_log.txt                            # Saved console output from original 15-experiment run
│   └── xgboost_run_log.txt                    # Saved console output from 5 XGBoost runs
│
├── audit/
│   ├── README.md                              # Verified facts vs. audited findings vs. limitations
│   ├── AUDIT_PROMPT_AND_RESPONSE.md           # Full self-audit Q&A
│   ├── audit_A.txt                            # Raw & sampled dataset checks
│   ├── audit_BG.txt                           # Report tables, methodology, title, 5% FPR checks
│   ├── audit_C.txt                            # Independent metric & pipeline re-run checks
│   ├── audit_D.txt                            # Exact duplicate & prefix-overlap checks
│   ├── audit_D2.txt                           # Shared-prefix accuracy sensitivity checks
│   └── Missing_Files.txt                      # Original inventory of absent artifacts
│
├── docs/
│   ├── project_overview.md                    # Objectives, scope, and research questions
│   ├── methodology.md                         # Sampling, feature extraction, pipelines, classifiers
│   ├── workflow.md                            # 10-stage reproducible pipeline & commands
│   ├── feature_configurations.md              # Detailed breakdown of FC1-FC5
│   ├── experiments.md                         # Full 15-experiment table and parameters
│   ├── evaluation.md                          # Metrics, bootstrap CIs, McNemar tests, limitations
│   └── references/
│       ├── README.md                          # Summaries & relevance of the 5 papers + template PDF
│       ├── Przystalski_2026_Stylometry_Short_Samples.pdf
│       ├── El_Attar_2026_Linguistic_Features_Analysis.pdf
│       ├── Aityan_2025_Lightweight_Stylometric_Detection.pdf
│       ├── Dugan_2024_RAID_Benchmark.pdf
│       ├── Kehkashan_2025_AI_Text_Detection_Review.pdf
│       └── Reference_Report_Format_Sujyoti_Jha.pdf
│
└── reports/
    ├── README.md                              # Guide to main report & supplementary artifacts
    ├── final_report.pdf                       # Main 7-chapter project report (PDF)
    ├── final_report.docx                      # Main 7-chapter project report (DOCX)
    ├── final_report.html                      # Intermediate HTML source
    ├── report_builder/                        # Report generation scripts (build, render, content)
    └── supplementary/                         # Preserved extension study (XGBoost & FC5 ablation)
        ├── README.md
        ├── Additional_Experimental_Study.docx
        ├── docs/
        ├── src/
        ├── results/
        ├── tables/
        └── figures/
```

---

## Complete List of Renamed and Relocated Files

| Original Path in ZIP (`Minor Project/...`) | New Path in `AI-Generated-Text-Detection/` | Action |
|---|---|---|
| `result/invek/Minor Project/project/src/config.py` | `src/config.py` | Relocated & refactored with `pathlib` |
| `result/invek/Minor Project/project/src/prepare_data.py` | `src/data/prepare_data.py` | Relocated & updated imports/paths |
| `result/invek/Minor Project/project/src/extract_features.py` | `src/features/extract_features.py` | Relocated & updated imports/paths |
| `result/invek/Minor Project/project/src/run_experiments.py` | `src/models/run_experiments.py` | Relocated & updated imports/paths |
| `result/invek/Minor Project/project/src/paired_tests.py` | `src/evaluation/paired_tests.py` | Relocated & updated imports/paths |
| `result/invek/Minor Project/project/src/make_figures.py` | `src/evaluation/make_figures.py` | Relocated & updated imports/paths |
| `result/invek/Minor Project/project/data/sample_train.csv` | `data/sampled/train/sample_train.csv` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/data/sample_test.csv` | `data/sampled/test/sample_test.csv` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/data/features_train.pkl` | `data/processed/features_train.pkl` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/data/features_test.pkl` | `data/processed/features_test.pkl` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/dataset_stats.json` | `data/metadata/dataset_stats.json` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/feature_groups.json` | `data/metadata/feature_groups.json` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/results_15_experiments.csv` | `results/experiment_metrics/results_15_experiments.csv` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/test_predictions.csv` | `results/predictions/test_predictions.csv` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/confusion_matrices.json` | `results/confusion_matrices/confusion_matrices.json` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/roc_points.json` | `results/roc_curves/roc_points.json` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/feature_effect_sizes_train.csv` | `results/feature_analysis/feature_effect_sizes_train.csv` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/model_interpretation.json` | `results/feature_analysis/model_interpretation.json` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/per_domain_accuracy.csv` | `results/domain_analysis/per_domain_accuracy.csv` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/mcnemar_tests.csv` | `results/statistical_tests/mcnemar_tests.csv` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/figures/*.png` (21 files) | `results/figures/*.png` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/outputs/run_log.txt` | `logs/run_log.txt` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/audit/*` (6 files) | `audit/*` | Relocated (byte-identical) |
| `Minor_Project_Experiment_Files/Missing_Files.txt` | `audit/Missing_Files.txt` | Relocated (byte-identical) |
| `result/invek/Minor Project/project/report/Minor_Project_Report.pdf` | `reports/final_report.pdf` | Renamed & relocated (byte-identical) |
| `result/invek/Minor Project/project/report/Minor_Project_Report.docx` | `reports/final_report.docx` | Renamed & relocated (byte-identical) |
| `result/invek/Minor Project/project/report/Minor_Project_Report.html` | `reports/final_report.html` | Renamed & relocated (byte-identical) |
| `result/invek/Minor Project/project/report/*.py` | `reports/report_builder/*.py` | Relocated & updated paths |
| `1-s2.0-S0957417425026181-main.pdf` | `docs/references/Przystalski_2026_Stylometry_Short_Samples.pdf` | Renamed & relocated |
| `1-s2.0-S1574013725000693-main.pdf` | `docs/references/Kehkashan_2025_AI_Text_Detection_Review.pdf` | Renamed & relocated |
| `2024.acl-long.674.pdf` | `docs/references/Dugan_2024_RAID_Benchmark.pdf` | Renamed & relocated |
| `2026.findings-aacl.10.pdf` | `docs/references/El_Attar_2026_Linguistic_Features_Analysis.pdf` | Renamed & relocated |
| `2511.21744v2.pdf` | `docs/references/Aityan_2025_Lightweight_Stylometric_Detection.pdf` | Renamed & relocated |
| `24afi09_MinorResearchReport.pdf` | `docs/references/Reference_Report_Format_Sujyoti_Jha.pdf` | Renamed & relocated |
| `result/invek/Minor Project/Additional_Experiments/Source_Code/xgboost_experiments.py` | `src/models/run_xgboost_experiments.py` | Relocated & refactored with `src.config` |
| `result/invek/Minor Project/Additional_Experiments/XGBoost_Results/results.csv` | `results/experiment_metrics/results_xgboost_experiments.csv` | Renamed & relocated (byte-identical) |
| `result/invek/Minor Project/Additional_Experiments/XGBoost_Results/sensitivity_excluding_prefix_overlap.csv` | `results/experiment_metrics/xgboost_sensitivity_excluding_prefix_overlap.csv` | Renamed & relocated (byte-identical) |
| `result/invek/Minor Project/Additional_Experiments/XGBoost_Results/predictions.csv` | `results/predictions/test_predictions_xgboost.csv` | Renamed & relocated (byte-identical) |
| *(Derived from `results_xgboost_experiments.csv` `tn,fp,fn,tp`)* | `results/confusion_matrices/confusion_matrices_xgboost.json` | Formatted JSON matching primary schema |
| `result/invek/Minor Project/Additional_Experiments/Figures/Figure_1_classifier_comparison.png` | `results/figures/fig_xgboost_classifier_comparison.png` | Renamed & relocated (byte-identical) |
| `result/invek/Minor Project/Additional_Experiments/XGBoost_Results/execution_log.txt` | `logs/xgboost_run_log.txt` | Renamed & relocated (byte-identical) |
| `result/invek/Minor Project/Additional_Experiments/` (remaining ablation & study files) | `reports/supplementary/*` | Relocated & updated paths |

### Intentionally Excluded from GitHub Repository
- **Raw MAGE CSVs** (`train.csv` 403.7 MB, `valid.csv` 72.3 MB, `test.csv` 71.7 MB): omitted because `train.csv` exceeds GitHub's 100 MB limit (documented in [`data/raw/README.md`](data/raw/README.md)).
- **Duplicate mirrors & nested ZIPs** (`Minor_Project_Experiment_Files/`, `Minor_Project_Experiment_Files.zip`, `Minor Project-20261201T164837Z-1-001.zip`, and duplicate top-level PDFs): deduplicated so each artifact exists once.
- **Python bytecode caches** (`__pycache__/*.pyc`) and the raw LLM instruction prompt (`instruction .txt`).
