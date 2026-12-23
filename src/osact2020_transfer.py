"""
IS661 Track 6 - same-construct transfer (RQ1), CPU only.

ArGuard -> OSACT 2022 changes both the domain and the label definition. To separate the two,
the TF-IDF + LR main configuration (word+char, normalised text, C chosen on dev in step 2) is
trained on OSACT 2022 and tested on OSACT 2020 (OSACT4): another Arabic Twitter dataset with the
same "offensive" label definition. The ArGuard-trained model is tested on OSACT 2020 too.
OSACT 2020 is never used for training or tuning. All labelled OSACT 2020 tweets (train + dev) are
used as the test set, after removing any tweet that also appears in OSACT 2022.

Usage (from src/, after clean_osact.py has been run):
    python clean_osact.py --raw ../data/raw/osact2020 --out ../data/clean/osact2020
    python osact2020_transfer.py
Output: results/tables/T10_osact2020_transfer.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from baseline_tfidf import load, build
from clean_data import dedup_key

ROOT = Path(__file__).resolve().parents[1]
data = load()
res = pd.read_csv(ROOT / "results" / "baseline" / "results.csv")

o20 = pd.concat([pd.read_csv(ROOT / "data" / "clean" / "osact2020" / f"{s}.csv") for s in ["train", "dev"]],
                ignore_index=True)
o20["y"] = (o20["label_off"] == "offensive").astype(int)
keys22 = set(pd.concat([data["OSACT2022"][s].text_clean for s in ["train", "dev", "test"]]).map(dedup_key))
k20 = o20.text_clean.map(dedup_key)
n_before = len(o20)
o20 = o20[~k20.isin(keys22) & ~k20.duplicated()].reset_index(drop=True)
print(f"OSACT 2020 test set: {len(o20)} tweets ({n_before - len(o20)} removed as duplicates/overlap), "
      f"{o20.y.mean():.1%} offensive")

rows = []
for src in ["OSACT2022", "ArGuard"]:
    C = float(res[(res.features == "word+char") & (res.text == "text_norm") & (res.train == src)
                  & (res.test == src)].C.iloc[0])
    model = build("word+char", C).fit(data[src]["train"].text_norm, data[src]["train"].y)
    for tgt, T in [("OSACT2022 test", data["OSACT2022"]["test"]), ("OSACT2020", o20)]:
        prob = model.predict_proba(T.text_norm.fillna(""))[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({"train": src, "test": tgt, "n": len(T), "C": C,
                     "macro_f1": round(f1_score(T.y, pred, average="macro"), 3),
                     "roc_auc": round(roc_auc_score(T.y, prob), 3),
                     "pred_harmful_rate": round(pred.mean(), 3), "true_harmful_rate": round(T.y.mean(), 3)})
out = pd.DataFrame(rows)
(ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
out.to_csv(ROOT / "results" / "tables" / "T10_osact2020_transfer.csv", index=False)
print(out.to_string(index=False))
