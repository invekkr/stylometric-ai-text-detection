# Reports Directory

## Main Project Report

- [`final_report.pdf`](final_report.pdf) — Complete 7-chapter academic minor project report (compiled PDF)
- [`final_report.docx`](final_report.docx) — Editable Word document version
- [`final_report.html`](final_report.html) — Intermediate HTML version used for PDF rendering
- [`report_builder/`](report_builder/) — Python scripts (`build.py`, `content_front.py`, `content_back.py`, `render.py`) that programmatically populate Chapters 4–7 from `data/` and `results/`

> **Note on Report Title & Audit Findings:** The cover page of `final_report.pdf` uses *"Feature Selection"* in its title, whereas the study actually compares five *Feature Configurations* (`FC1`–`FC5`). Known methodological limitations and audit findings (such as prompt-prefix overlap and the absence of 5% FPR threshold calibration) are documented transparently in [`audit/README.md`](../audit/README.md).

## Supplementary Study

- [`supplementary/`](supplementary/README.md) — Post-report supplementary experiments (XGBoost comparison, FC5 leave-one-group-out ablation, 5-seed robustness check, and prefix-overlap sensitivity analysis), cleanly separated from the core 15 experiments.
