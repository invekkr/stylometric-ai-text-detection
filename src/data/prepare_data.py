"""Step 1-2: build the balanced working sample from the MAGE train/test CSV files.

Only human texts and machine texts produced with the 'continuation' prompt type are used
(as in El Attar et al.), so prompt type is not a source of variation.
Labels are re-derived from the `src` column (MAGE's own `label` uses 1 = human).
"""
from pathlib import Path
import re
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from src.config import (
    DATASET_STATS_FILE,
    MIN_WORDS,
    RAW_DATA_DIR,
    SEED,
    TEST_PER_CLASS_PER_DOMAIN,
    TRAIN_PER_CLASS_PER_DOMAIN,
    ensure_output_dirs,
    raw_split_file,
    sampled_split_file,
)


def load(split: str) -> pd.DataFrame:
    """Load a raw MAGE split CSV, verify labels against `src`, filter to human + continuation, and clean whitespace."""
    raw_path = raw_split_file(split)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw MAGE file not found at {raw_path}. "
            f"Download train.csv and test.csv from https://huggingface.co/datasets/yaful/MAGE "
            f"and place them in {RAW_DATA_DIR} (see data/raw/README.md). "
            f"If you already have data/sampled/ and data/processed/, you can skip data preparation."
        )
    d = pd.read_csv(raw_path)
    d["is_human"] = d.src.str.contains("_human")
    d["prompt"] = d.src.str.extract(r"_machine_(continuation|topical|specified)")[0]
    d["domain"] = d.src.str.split("_human|_machine", regex=True).str[0]
    d["generator"] = d.src.str.extract(r"_machine_(?:continuation|topical|specified)_(.+)$")[0]
    # sanity check against MAGE's own label (1 = human)
    assert ((d.label == 1) == d.is_human).all()
    d = d[d.is_human | (d.prompt == "continuation")].copy()
    d["label_ai"] = (~d.is_human).astype(int)
    # minimal cleaning: collapse whitespace
    d["text"] = d.text.map(lambda t: re.sub(r"\s+", " ", t).strip())
    d["n_words_raw"] = d.text.str.split().str.len()
    return d


def sample(d: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Filter by minimum word count and draw a balanced sample stratified by domain and class."""
    d = d[d.n_words_raw >= MIN_WORDS]
    parts = []
    for dom, g in d.groupby("domain"):
        for lab, h in g.groupby("label_ai"):
            parts.append(h.sample(n=per_class, random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    """Run data preparation for train and test splits and save sampled CSVs and dataset stats."""
    ensure_output_dirs()
    stats = {}
    for split, n in (("train", TRAIN_PER_CLASS_PER_DOMAIN), ("test", TEST_PER_CLASS_PER_DOMAIN)):
        full = load(split)
        stats[split] = {
            "available_continuation_plus_human": len(full),
            "after_min_words_filter": int((full.n_words_raw >= MIN_WORDS).sum()),
        }
        s = sample(full, n, SEED)
        s = s[["text", "label_ai", "domain", "generator", "src"]]
        s.to_csv(sampled_split_file(split), index=False)
        stats[split]["sampled"] = len(s)
        stats[split]["ai"] = int(s.label_ai.sum())
        stats[split]["human"] = int((1 - s.label_ai).sum())
        stats[split]["generators_in_sample"] = int(s.generator.nunique())
        print(split, stats[split])
    pd.Series(stats).to_json(DATASET_STATS_FILE, indent=2)


if __name__ == "__main__":
    main()
