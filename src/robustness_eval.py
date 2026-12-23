"""
IS661 Track 6 - Step 5b: robustness evaluation (RQ2).

Each model is trained on a dataset's train split (as before) and scored on that dataset's
1,000-text test subset in its original form and in every perturbed form (data/robustness/).
Robustness = drop in macro-F1 from the original subset.

Prediction files: results/robustness/pred_<model>_<dataset>_<perturbation>[_seed-<s>].csv  (id, y, pred[, prob])
    - TF-IDF+LR : written by this script (CPU, about 1 minute)
    - MARBERTv2 : written by src/finetune_transformer.py --robustness   (GPU)
    - ALLaM-7B  : written by src/llm_classify.py --robustness           (GPU)
Usage:
    python src/robustness_eval.py --tfidf        # fit TF-IDF (main configuration, C chosen on dev in step 2) and score
    python src/robustness_eval.py --summarise    # table of macro-F1 and drops for every model found
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
RB = ROOT / "data" / "robustness"
OUT = ROOT / "results" / "robustness"
PERTS = ["original", "diacritics", "elongation", "obfuscation", "arabizi", "typos", "emoji"]
DATASETS = ["ArGuard", "OSACT2022"]


def robustness_files(name):
    return {p: pd.read_csv(RB / f"{name}_{p}.csv") for p in PERTS}


def save_pred(model, name, pert, df, pred, prob=None, seed=None):
    OUT.mkdir(parents=True, exist_ok=True)
    o = pd.DataFrame({"id": df.id, "y": df.y, "pred": np.asarray(pred).astype(int)})
    if prob is not None:
        o["prob"] = prob
    suffix = f"_seed-{seed}" if seed is not None else ""
    o.to_csv(OUT / f"pred_{model}_{name}_{pert}{suffix}.csv", index=False)


def run_tfidf():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from baseline_tfidf import load, build
    data = load()
    res = pd.read_csv(ROOT / "results" / "baseline" / "results.csv")
    for name in DATASETS:
        row = res[(res.features == "word+char") & (res.text == "text_norm") & (res.train == name) & (res.test == name)].iloc[0]
        C = float(row.C)                       # chosen on dev in step 2
        model = build("word+char", C).fit(data[name]["train"].text_norm, data[name]["train"].y)
        for pert, df in robustness_files(name).items():
            prob = model.predict_proba(df.text_norm.fillna(""))[:, 1]
            save_pred("TF-IDF+LR", name, pert, df, (prob >= 0.5).astype(int), prob)
        print(f"TF-IDF+LR {name}: C={C} done")


def summarise():
    rows = []
    for f in sorted(OUT.glob("pred_*.csv")):
        if "quicktest" in f.stem:
            continue
        parts = f.stem.split("_")             # pred, model, dataset, pert[, seed-x]
        model, name, pert = parts[1], parts[2], parts[3]
        seed = parts[4] if len(parts) > 4 else "-"
        d = pd.read_csv(f)
        groups = [(name, d)]
        if name == "ArGuard":   # overall score is dominated by the MSA shortcut; also report dialect prompts alone
            dial = pd.read_csv(RB / "ArGuard_original.csv")[["id", "dialect_code"]]
            dd = d.merge(dial, on="id")
            groups.append(("ArGuard-dialects", dd[dd.dialect_code != "MSA"]))
        for gname, gd in groups:
            rows.append({"model": model, "dataset": gname, "perturbation": pert, "seed": seed,
                         "macro_f1": f1_score(gd.y, gd.pred, average="macro"), "pred_harmful_rate": gd.pred.mean()})
    r = pd.DataFrame(rows)
    g = r.groupby(["model", "dataset", "perturbation"]).agg(macro_f1=("macro_f1", "mean"), std=("macro_f1", "std"),
                                                            n_seeds=("seed", "count"),
                                                            pred_harmful_rate=("pred_harmful_rate", "mean")).reset_index()
    base = g[g.perturbation == "original"].set_index(["model", "dataset"]).macro_f1
    g["drop"] = g.apply(lambda x: x.macro_f1 - base.get((x.model, x.dataset), np.nan), axis=1)
    g.round(4).to_csv(OUT / "summary.csv", index=False)
    wide = g.pivot_table(index=["dataset", "perturbation"], columns="model", values="drop").reindex(PERTS, level=1)
    absol = g.pivot_table(index=["dataset", "perturbation"], columns="model", values="macro_f1").reindex(PERTS, level=1)
    absol.round(3).to_csv(OUT / "table_macro_f1.csv")
    wide.round(3).to_csv(OUT / "table_drop.csv")
    return absol, wide


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfidf", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    if a.tfidf:
        run_tfidf()
    if a.summarise or a.tfidf:
        absol, drop = summarise()
        print("\nmacro-F1\n", absol.round(3).to_string(), "\n\ndrop vs original\n", drop.round(3).to_string())


if __name__ == "__main__":
    main()
