"""
IS661 Track 6 - Step 6b: inter-annotator agreement on the error categories.

Reads the "Agreement" sheet of docs/Track6_Error_Analysis.xlsx: 28 errors coded independently by two authors
(first coder = the main annotation in the Error_Analysis sheet, second coder = blind re-annotation).
Reports Cohen's kappa on the main category with a 95% percentile bootstrap interval (2,000 resamples, seed 42),
and kappa on the gold_label_ok judgement.

Usage: python src/compute_kappa.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]


def main():
    a = pd.read_excel(ROOT / "docs" / "Track6_Error_Analysis.xlsx", sheet_name="Agreement")
    a = a[pd.to_numeric(a["#"], errors="coerce").notna()]          # skip the summary lines under the table
    x, y = a.first_main_category.astype(str).values, a.second_main_category.astype(str).values
    k = cohen_kappa_score(x, y)
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        boots.append(cohen_kappa_score(x[i], y[i]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    print(f"rows: {len(a)}   agreement on main category: {(x == y).sum()}/{len(a)}")
    print(f"Cohen's kappa (main category): {k:.3f}   95% bootstrap CI [{lo:.2f}, {hi:.2f}]")
    g = cohen_kappa_score(a.first_gold_label_ok.astype(str), a.second_gold_label_ok.astype(str))
    print(f"Cohen's kappa (gold_label_ok): {g:.2f}")


if __name__ == "__main__":
    main()
