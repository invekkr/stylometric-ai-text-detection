# Source Code Documentation (`src/`)

All core Python source code for the 15-experiment study resides here. Every file path and experimental constant is centralized in [`config.py`](config.py) using `pathlib.Path`.

## Module Structure

| File | Responsibility | Stage |
|---|---|---|
| [`config.py`](config.py) | Central `pathlib` path registry, seeds, sampling quotas, TF-IDF & classifier settings, label constants | All |
| [`data/prepare_data.py`](data/prepare_data.py) | Loads raw MAGE CSVs, re-derives `label_ai` from `src`, filters to continuation + `>= 30` words, draws 12k/4k stratified samples | Step 1–2 |
| [`features/extract_features.py`](features/extract_features.py) | Extracts 63 per-document features (FC1=14, FC2=22, FC3=27) using `spaCy` (`en_core_web_sm`) and `textstat` | Step 3–4 |
| [`models/run_experiments.py`](models/run_experiments.py) | Runs the 15 primary scikit-learn `Pipeline` experiments (5 configs × 3 classifiers), bootstrap CIs, Cohen's *d*, per-domain accuracy | Step 5–9 |
| [`models/run_xgboost_experiments.py`](models/run_xgboost_experiments.py) | Runs the 5 additional XGBoost experiments (`X1`–`X5` across `FC1`–`FC5`), bootstrap CIs, McNemar tests vs. LR/SVM/RF, and prefix-overlap sensitivity | Additional |
| [`evaluation/paired_tests.py`](evaluation/paired_tests.py) | Computes 33 exact two-sided McNemar tests on saved test predictions | Post-hoc evaluation |
| [`evaluation/make_figures.py`](evaluation/make_figures.py) | Generates all 21 conceptual diagrams and data-driven result figures | Visualization |
| [`utils/path_setup.py`](utils/path_setup.py) | Helper for direct script execution | Utility |

## Execution Order

Use the wrapper scripts in [`scripts/`](../scripts/) from the repository root:

```bash
python scripts/run_preprocessing.py       # Requires raw train.csv & test.csv in data/raw/
python scripts/run_feature_extraction.py  # Requires data/sampled/ + spacy en_core_web_sm
python scripts/run_experiments.py         # Runs the 15 primary experiments -> writes results/
python scripts/run_xgboost.py             # Runs the 5 additional XGBoost experiments -> writes results/
python scripts/run_evaluation.py          # Computes McNemar tests + generates 21 figures
```

Or run modules directly with `python -m`:

```bash
python -m src.data.prepare_data
python -m src.features.extract_features
python -m src.models.run_experiments
python -m src.models.run_xgboost_experiments
python -m src.evaluation.paired_tests
python -m src.evaluation.make_figures
```
