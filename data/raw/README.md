# Raw MAGE Dataset Directory

This directory is the expected location for the original raw MAGE CSV files if you want to re-run **Step 1–2 (`scripts/run_preprocessing.py`)** from scratch.

## Expected Files (Not Included in Repository)

- `train.csv` (~403.7 MB, 319,071 rows)
- `test.csv` (~71.7 MB, 56,819 rows)
- *(Optional, not used by project scripts)* `valid.csv` (~72.3 MB, 56,792 rows)

## Why They Are Omitted

GitHub enforces a **100 MB hard file-size limit** (and warns at 50 MB). Because `train.csv` is ~404 MB, raw MAGE CSVs are excluded via `.gitignore` (`data/raw/*.csv`).

## How to Obtain the Original Dataset

1. Visit the Hugging Face dataset repository: <https://huggingface.co/datasets/yaful/MAGE>
2. Download `train.csv` and `test.csv` (e.g., via the Hugging Face web interface or `datasets` / `huggingface_hub`).
3. Place `train.csv` and `test.csv` directly in this folder (`data/raw/`).
4. Run:
   ```bash
   python scripts/run_preprocessing.py
   ```

> **Note:** You do **not** need the raw files to extract features, run the 15 experiments, compute McNemar tests, or regenerate figures, because `data/sampled/` and `data/processed/` are already included in this repository.
