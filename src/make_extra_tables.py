"""
IS661 Track 6 - additional tables, complementing make_tables.py (CPU, a few seconds).

Reads only saved prediction files and writes to results/tables/:
    T11_dialect_subset.csv    paper Table 5: macro-F1 per dialect on the 1,000-item ArGuard subset
    T12_confusion_subset.csv  paper Table 12: confusion counts and recall/precision on both subsets
    T13_test_blocks.csv       ArGuard test split at id 4808: every later row is a safe MSA prompt

Usage: python src/make_extra_tables.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from make_tables import DS, marb_full, mf, on_ids, save, subset_ids, subset_models, tfidf_full

LAST_MIXED_ID = 4808
MODELS = ["TF-IDF + LR", "MARBERTv2 prob. ensemble (3 seeds)", "ALLaM-7B zero-shot (thr 0.5)"]


def seeds(values):
    return f"{np.mean(values):.3f} ± {np.std(values, ddof=1):.3f}"


def dialect_subset():
    dialect = on_ids(tfidf_full("ArGuard", "ArGuard"), subset_ids("ArGuard")).dialect_code.values
    models = subset_models("ArGuard")
    y, tfidf = models[MODELS[0]][:2]
    marbert = models[MODELS[1]][3]
    allam = models[MODELS[2]][1]
    groups = {d: dialect == d for d in ["MSA", "SYR", "MOR", "PAL", "EGY", "ALG"]}
    groups["All dialects"] = dialect != "MSA"
    rows = [{"dialect": name, "n": int(k.sum()), "tfidf": round(mf(y[k], tfidf[k]), 3),
             "marbert_mean_of_seeds": seeds([mf(y[k], p[k]) for p in marbert]),
             "allam_zero": round(mf(y[k], allam[k]), 3)} for name, k in groups.items()]
    save(pd.DataFrame(rows), "T11_dialect_subset.csv")


def confusion_subset():
    rows = []
    for ds in DS:
        models = subset_models(ds)
        for name in MODELS:
            y, pred = models[name][:2]
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            rows.append({"dataset": ds, "model": name, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                         "safe_recall": round(tn / (tn + fp), 3), "harmful_recall": round(tp / (tp + fn), 3),
                         "harmful_precision": round(tp / (tp + fp), 3)})
    save(pd.DataFrame(rows), "T12_confusion_subset.csv")


def test_blocks():
    tfidf = tfidf_full("ArGuard", "ArGuard")
    marbert = marb_full("ArGuard", "ArGuard")
    safe_recall = lambda df, k: 1 - df.pred[k & (df.y == 0)].mean()
    rows = []
    for name, k in [("full test", tfidf.id > 0), (f"id <= {LAST_MIXED_ID}", tfidf.id <= LAST_MIXED_ID),
                    (f"id > {LAST_MIXED_ID}", tfidf.id > LAST_MIXED_ID)]:
        both_classes = tfidf.y[k].nunique() == 2      # macro-F1 is not meaningful on a one-class block
        rows.append({"block": name, "n": int(k.sum()), "unsafe_share": round(tfidf.y[k].mean(), 3),
                     "tfidf_macro_f1": round(mf(tfidf.y[k], tfidf.pred[k]), 3) if both_classes else "",
                     "marbert_macro_f1": seeds([mf(m.y[k], m.pred[k]) for m in marbert]) if both_classes else "",
                     "tfidf_safe_recall": round(safe_recall(tfidf, k), 3),
                     "marbert_safe_recall": round(np.mean([safe_recall(m, k) for m in marbert]), 3)})
    save(pd.DataFrame(rows), "T13_test_blocks.csv")


if __name__ == "__main__":
    dialect_subset()
    confusion_subset()
    test_blocks()
