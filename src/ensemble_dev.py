"""
IS661 Track 6 - Step 5c: confirm the MARBERTv2 + ALLaM combination with a rule chosen on DEV only.

The simple average of the two models' probabilities reported in step 4 is exploratory (it was defined
after the test results were known). Here the combination is fixed on the 300-text dev subsets and then
applied once to the test subsets (original and perturbed):
    p = w * p_MARBERT + (1 - w) * p_ALLaM ,  harmful if p >= t
    w in {0, 0.1, ..., 1}, t in {0.05, ..., 0.95}; (w, t) = argmax dev macro-F1, separately per dataset and seed.
Inputs:  results/robustness/dev_*.csv and pred_*.csv (MARBERTv2 seeds 42-44, ALLaM-7B zero-shot)
Output:  results/robustness/ensemble_dev_choice.csv, results/robustness/ensemble_test.csv
Usage:   python src/ensemble_dev.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "robustness"
PERTS = ["original", "diacritics", "elongation", "obfuscation", "arabizi", "typos", "emoji"]
W = np.round(np.arange(0, 1.01, 0.1), 1)
T = np.round(np.arange(0.05, 0.96, 0.05), 2)


def choose(y, pm, pa):
    best = (-1, None, None)
    for w in W:
        p = w * pm + (1 - w) * pa
        for t in T:
            f = f1_score(y, (p >= t).astype(int), average="macro")
            if f > best[0] + 1e-9:
                best = (f, w, t)
    return best


def main():
    choices, rows = [], []
    for name in ["ArGuard", "OSACT2022"]:
        da = pd.read_csv(R / f"dev_ALLaM-7B_{name}.csv")
        dial = pd.read_csv(ROOT / "data" / "robustness" / "ArGuard_original.csv")[["id", "dialect_code"]] if name == "ArGuard" else None
        for seed in [42, 43, 44]:
            dm = pd.read_csv(R / f"dev_MARBERTv2_{name}_seed-{seed}.csv").merge(da[["id", "prob"]], on="id", suffixes=("_m", "_a"))
            f, w, t = choose(dm.y.values, dm.prob_m.values, dm.prob_a.values)
            choices.append({"dataset": name, "seed": seed, "dev_macro_f1": f, "w_marbert": w, "threshold": t})
            for pert in PERTS:
                m = pd.read_csv(R / f"pred_MARBERTv2_{name}_{pert}_seed-{seed}.csv")
                a = pd.read_csv(R / f"pred_ALLaM-7B_{name}_{pert}.csv")
                x = m.merge(a[["id", "prob"]], on="id", suffixes=("_m", "_a"))
                x["pred"] = ((w * x.prob_m + (1 - w) * x.prob_a) >= t).astype(int)
                groups = [(name, x)]
                if dial is not None:
                    xd = x.merge(dial, on="id")
                    groups.append(("ArGuard-dialects", xd[xd.dialect_code != "MSA"]))
                    groups.append(("ArGuard-MSA", xd[xd.dialect_code == "MSA"]))
                for g, gd in groups:
                    rows.append({"dataset": g, "perturbation": pert, "seed": seed,
                                 "macro_f1": f1_score(gd.y, gd.pred, average="macro")})
    ch = pd.DataFrame(choices)
    ch.round(4).to_csv(R / "ensemble_dev_choice.csv", index=False)
    res = pd.DataFrame(rows).groupby(["dataset", "perturbation"]).macro_f1.agg(["mean", "std"]).reset_index()
    base = res[res.perturbation == "original"].set_index("dataset")["mean"]
    res["drop"] = res["mean"] - res.dataset.map(base)
    res.round(4).to_csv(R / "ensemble_test.csv", index=False)
    print("dev choices\n", ch.round(3).to_string(index=False))
    print("\ntest (combination chosen on dev)\n", res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
