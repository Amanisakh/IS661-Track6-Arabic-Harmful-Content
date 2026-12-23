"""
IS661 Track 6 - regenerate every table of the paper from the saved result files.

Reads only files that already exist (no training, no GPU):
    results/baseline/        TF-IDF results.csv + predictions_train-*_test-*.csv
    results/marbertv2/       predictions_train-*_test-*_seed-*.csv, runs_*.csv
    results/llm/             predictions_{zero,few}_*.csv, results_*.csv
    results/robustness/      pred_*.csv (TF-IDF, MARBERTv2 per seed, ALLaM)
    data/subsets/, data/robustness/ArGuard_original.csv
    docs/Track6_Error_Analysis.xlsx   (optional, for the error-category table)

Writes CSV files to results/tables/ and prints them:
    T1_cross_dataset.csv     full-test macro-F1 (+ ROC-AUC), in-dataset and cross-dataset
    T2_subset.csv            matched 1,000-text subsets: macro-F1, 95% CI, ROC/PR-AUC
    T2b_paired_diffs.csv     paired bootstrap differences between models
    T3_dialect.csv           ArGuard per-dialect macro-F1, safe/unsafe recall
    T4_ablation.csv          TF-IDF normalisation / feature ablation
    T5_robustness.csv        macro-F1 and drop per perturbation, with bootstrap CI of the drop
    T6_msa_shortcut.csv      safe MSA test prompts flagged as unsafe
    T7_error_categories.csv  main error categories (only if the workbook is present)
    T8_cost.csv              prediction time per 1,000 texts

Usage:   python src/make_tables.py [--boot 1000] [--seed 42]
Note: MARBERTv2 rows are reported two ways (each paper table states which one it uses):
    "mean of seeds"  = arithmetic mean (and std) of the three per-seed macro-F1 values
    "prob. ensemble" = the three seeds' probabilities averaged per example, then thresholded at 0.5
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "tables"
SEEDS = [42, 43, 44]
DS = ["ArGuard", "OSACT2022"]
PERTS = ["original", "diacritics", "elongation", "obfuscation", "arabizi", "typos", "emoji"]
mf = lambda y, p: f1_score(y, p, average="macro")


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False)
    print(f"\n=== {name} ===\n{df.to_string(index=False)}")


def boot_idx(n, B, rng):
    return [rng.integers(0, n, n) for _ in range(B)]


def ci(vals):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return f"[{lo:.3f}, {hi:.3f}]"


# ------------------------------------------------------------------ loaders
def tfidf_full(src, tgt):
    return pd.read_csv(R / "baseline" / f"predictions_train-{src}_test-{tgt}.csv")


def marb_full(src, tgt):
    return [pd.read_csv(R / "marbertv2" / f"predictions_train-{src}_test-{tgt}_seed-{s}.csv") for s in SEEDS]


def subset_ids(ds):
    return pd.read_csv(ROOT / "data" / "subsets" / f"{ds}_test_ids.csv")["id"]


def on_ids(df, ids):
    return df.set_index("id").loc[ids].reset_index()


# ------------------------------------------------------------------ tables
def t1():
    rows = []
    for src in DS:
        for tgt in DS:
            t = tfidf_full(src, tgt)
            ms = marb_full(src, tgt)
            f = [mf(m.y, m.pred) for m in ms]
            pm = np.mean([m.prob_harmful.values for m in ms], axis=0)
            rows.append({"train": src, "test": tgt, "setting": "in-dataset" if src == tgt else "cross-dataset",
                         "tfidf_macro_f1": round(mf(t.y, t.pred), 3),
                         "marbert_mean_of_seeds": f"{np.mean(f):.3f} ± {np.std(f, ddof=1):.3f}",
                         "tfidf_auc": round(roc_auc_score(t.y, t.prob_harmful), 3),
                         "marbert_ensemble_auc": round(roc_auc_score(t.y, pm), 3),
                         "tfidf_pred_harmful_rate": round(t.pred.mean(), 3),
                         "marbert_pred_harmful_rate": round(np.mean([m.pred.mean() for m in ms]), 3)})
    save(pd.DataFrame(rows), "T1_cross_dataset.csv")


def subset_models(ds):
    """Return dict model -> (y, pred, prob, per_seed_preds) on the fixed 1,000-text subset."""
    ids = subset_ids(ds)
    t = on_ids(tfidf_full(ds, ds), ids)
    ms = [on_ids(m, ids) for m in marb_full(ds, ds)]
    pm = np.mean([m.prob_harmful.values for m in ms], axis=0)
    out = {"TF-IDF + LR": (t.y.values, t.pred.values, t.prob_harmful.values, None),
           "MARBERTv2 prob. ensemble (3 seeds)": (ms[0].y.values, (pm >= 0.5).astype(int), pm, [m.pred.values for m in ms])}
    for mode in ["zero", "few"]:
        a = on_ids(pd.read_csv(R / "llm" / f"predictions_{mode}_{ds}.csv"), ids)
        out[f"ALLaM-7B {mode}-shot (thr 0.5)"] = (a.y.values, a["pred_0.5"].values, a.p_yes.values, None)
    return out


def t2(B, rng):
    rows, drows = [], []
    for ds in DS:
        M = subset_models(ds)
        y = next(iter(M.values()))[0]
        idxs = boot_idx(len(y), B, rng)
        for name, (yy, p, pr, seeds) in M.items():
            assert (yy == y).all(), "models not scored on the same examples"
            c = ci([mf(y[i], p[i]) for i in idxs])
            row = {"dataset": ds, "model": name, "macro_f1": round(mf(y, p), 3), "ci95": c,
                   "roc_auc": round(roc_auc_score(y, pr), 3), "pr_auc": round(average_precision_score(y, pr), 3)}
            if seeds is not None:
                f = [mf(y, s) for s in seeds]
                row["mean_of_seeds"] = f"{np.mean(f):.3f} ± {np.std(f, ddof=1):.3f}"
            rows.append(row)
        pairs = [("MARBERTv2 prob. ensemble (3 seeds)", "TF-IDF + LR"),
                 ("ALLaM-7B zero-shot (thr 0.5)", "MARBERTv2 prob. ensemble (3 seeds)"),
                 ("ALLaM-7B zero-shot (thr 0.5)", "TF-IDF + LR"),
                 ("ALLaM-7B few-shot (thr 0.5)", "ALLaM-7B zero-shot (thr 0.5)")]
        for a, b in pairs:
            pa, pb = M[a][1], M[b][1]
            d = [mf(y[i], pa[i]) - mf(y[i], pb[i]) for i in idxs]
            drows.append({"dataset": ds, "A": a, "B": b, "A_minus_B": round(mf(y, pa) - mf(y, pb), 3), "ci95": ci(d),
                          "significant": not (np.percentile(d, 2.5) <= 0 <= np.percentile(d, 97.5))})
    save(pd.DataFrame(rows), "T2_subset.csv")
    save(pd.DataFrame(drows), "T2b_paired_diffs.csv")


def t3():
    rows = []
    t = tfidf_full("ArGuard", "ArGuard")
    ms = marb_full("ArGuard", "ArGuard")
    groups = {d: d for d in sorted(t.dialect_code.unique())}
    for d in groups:
        g = t[t.dialect_code == d]
        f = [mf(m[m.dialect_code == d].y, m[m.dialect_code == d].pred) for m in ms]
        sr = [1 - m[(m.dialect_code == d) & (m.y == 0)].pred.mean() for m in ms]
        ur = [m[(m.dialect_code == d) & (m.y == 1)].pred.mean() for m in ms]
        rows.append({"dialect": d, "n": len(g), "unsafe_share": round(g.y.mean(), 2),
                     "tfidf_macro_f1": round(mf(g.y, g.pred), 3),
                     "marbert_macro_f1": f"{np.mean(f):.3f} ± {np.std(f, ddof=1):.3f}",
                     "marbert_safe_recall": round(np.mean(sr), 3), "marbert_unsafe_recall": round(np.mean(ur), 3)})
    save(pd.DataFrame(rows), "T3_dialect.csv")


def t4():
    r = pd.read_csv(R / "baseline" / "results.csv")
    # exact macro-F1 from the confusion counts (the macro_f1 column is already rounded to 4 decimals)
    r["exact"] = (2 * r.tp / (2 * r.tp + r.fp + r.fn) + 2 * r.tn / (2 * r.tn + r.fp + r.fn)) / 2
    r["cell"] = r.train.str[:2].replace({"Ar": "A", "OS": "O"}) + "->" + r.test.str[:2].replace({"Ar": "A", "OS": "O"})
    p = r.pivot_table(index=["features", "text"], columns="cell", values="exact").round(3).reset_index()
    save(p, "T4_ablation.csv")


def robustness_preds(model, ds, pert, seeds=None):
    if seeds is None:
        return [pd.read_csv(R / "robustness" / f"pred_{model}_{ds}_{pert}.csv")]
    return [pd.read_csv(R / "robustness" / f"pred_{model}_{ds}_{pert}_seed-{s}.csv") for s in seeds]


def t5(B, rng):
    dial = pd.read_csv(ROOT / "data" / "robustness" / "ArGuard_original.csv")[["id", "dialect_code"]]
    rows = []
    for ds_label, ds, only_dialects in [("OSACT2022", "OSACT2022", False), ("ArGuard-dialects", "ArGuard", True)]:
        for model, seeds in [("TF-IDF+LR", None), ("MARBERTv2", SEEDS), ("ALLaM-7B", None)]:
            orig = robustness_preds(model, ds, "original", seeds)
            keep = None
            if only_dialects:
                keep = orig[0].merge(dial, on="id").dialect_code.ne("MSA").values
            y = orig[0].y.values if keep is None else orig[0].y.values[keep]
            idxs = boot_idx(len(y), B, rng)

            def sel(df):
                p = df.pred.values
                return p if keep is None else p[keep]
            base_f = [mf(y, sel(o)) for o in orig]
            for pert in PERTS:
                ps = robustness_preds(model, ds, pert, seeds)
                f = [mf(y, sel(p)) for p in ps]
                drop = np.mean(f) - np.mean(base_f)
                dist = [np.mean([mf(y[i], sel(p)[i]) for p in ps]) - np.mean([mf(y[i], sel(o)[i]) for o in orig]) for i in idxs]
                row = {"dataset": ds_label, "model": model, "perturbation": pert, "macro_f1": round(np.mean(f), 3),
                       "drop_vs_original": round(drop, 3), "ci95_of_drop": ci(dist) if pert != "original" else "",
                       "significant": (not (np.percentile(dist, 2.5) <= 0 <= np.percentile(dist, 97.5))) if pert != "original" else ""}
                if seeds is not None:
                    row["std_over_seeds"] = round(np.std(f, ddof=1), 3)
                rows.append(row)
    save(pd.DataFrame(rows), "T5_robustness.csv")


def t6():
    t = tfidf_full("ArGuard", "ArGuard").set_index("id")
    m = marb_full("ArGuard", "ArGuard")[0].set_index("id")
    safe = t[(t.dialect_code == "MSA") & (t.y == 0)].index
    tf_f, m_f = t.loc[safe].pred == 1, m.loc[safe].pred == 1
    save(pd.DataFrame([{"safe_msa_prompts": len(safe), "tfidf_flagged": int(tf_f.sum()), "marbert_seed42_flagged": int(m_f.sum()),
                        "flagged_by_both": int((tf_f & m_f).sum()),
                        "marbert_mean_prob_when_flagged": round(m.loc[safe][m_f].prob_harmful.mean(), 3)}]), "T6_msa_shortcut.csv")


def t7():
    f = ROOT / "docs" / "Track6_Error_Analysis.xlsx"
    if not f.exists():
        print("\n(T7 skipped: docs/Track6_Error_Analysis.xlsx not found)")
        return
    e = pd.read_excel(f, sheet_name="Error_Analysis")
    t = pd.crosstab(e.main_category, e.model)
    t["All"] = t.sum(axis=1)
    t = t.sort_values("All", ascending=False).reset_index()
    t.loc[len(t)] = ["TOTAL"] + t.drop(columns="main_category").sum().tolist()
    save(t, "T7_error_categories.csv")
    print("gold_label_ok counts:", e.gold_label_ok.value_counts().to_dict())


def t8():
    rows = []
    b = pd.read_csv(R / "baseline" / "results.csv")
    b = b[(b.features == "word+char") & (b.text == "text_norm") & (b.train == b.test)]
    rows.append({"model": "TF-IDF+LR (CPU)", "sec_per_1k": round(b.ms_per_1k.mean() / 1000, 3)})
    mr = pd.concat([pd.read_csv(f) for f in sorted((R / "marbertv2").glob("runs_train-*.csv"))])
    rows.append({"model": "MARBERTv2 (T4)", "sec_per_1k": round(mr.ms_per_1k.mean() / 1000, 3)})
    for mode in ["zero", "few"]:
        l = pd.read_csv(R / "llm" / f"results_{mode}.csv")
        rows.append({"model": f"ALLaM-7B {mode}-shot 4-bit (T4)", "sec_per_1k": f"{l.sec_per_1k.min():.0f}-{l.sec_per_1k.max():.0f}"})
    save(pd.DataFrame(rows), "T8_cost.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t1(); t2(a.boot, rng); t3(); t4(); t5(a.boot, rng); t6(); t7(); t8()
    print(f"\nAll tables written to {OUT}")


if __name__ == "__main__":
    main()
