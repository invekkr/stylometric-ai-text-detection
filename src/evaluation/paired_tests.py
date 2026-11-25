"""Exact McNemar tests on the saved test-set predictions (no refitting)."""
import itertools
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from scipy.stats import binomtest

from src.config import MCNEMAR_TESTS_FILE, TEST_PREDICTIONS_FILE, ensure_output_dirs


def mcnemar_pair(pred_df: pd.DataFrame, y, a: str, b: str):
    """Compute exact two-sided McNemar test counts and p-value for models a and b."""
    ca, cb = (pred_df[a].values == y), (pred_df[b].values == y)
    n01 = int(((~ca) & cb).sum())
    n10 = int((ca & (~cb)).sum())
    pv = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return n10, n01, pv


def main() -> None:
    """Run all 33 paired exact McNemar tests and write mcnemar_tests.csv."""
    ensure_output_dirs()
    p = pd.read_csv(TEST_PREDICTIONS_FILE)
    y = p.label.values
    rows = []
    for cfg in ["FC1", "FC2", "FC3", "FC4", "FC5"]:
        for a, b in itertools.combinations(["LR", "SVM", "RF"], 2):
            r = mcnemar_pair(p, y, f"{cfg}_{a}", f"{cfg}_{b}")
            rows.append(dict(kind="classifier", context=cfg, A=a, B=b, A_only_correct=r[0], B_only_correct=r[1], p=r[2]))
    for clf in ["LR", "SVM", "RF"]:
        for a, b in [("FC5", "FC1"), ("FC5", "FC4"), ("FC1", "FC4"), ("FC1", "FC2"), ("FC1", "FC3"), ("FC2", "FC3")]:
            r = mcnemar_pair(p, y, f"{a}_{clf}", f"{b}_{clf}")
            rows.append(dict(kind="config", context=clf, A=a, B=b, A_only_correct=r[0], B_only_correct=r[1], p=r[2]))
    d = pd.DataFrame(rows)
    d.to_csv(MCNEMAR_TESTS_FILE, index=False)
    print(d.round(4).to_string())


if __name__ == "__main__":
    main()
