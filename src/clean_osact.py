"""
IS661 Track 6 - Step 1b: load and clean OSACT 2020 (OSACT4) Arabic offensive / hate-speech tweets.
Uses the same cleaning functions as clean_data.py so both datasets are processed identically.

Usage:
    python src/clean_osact.py --raw data/raw/osact2020 --out data/clean/osact2020

Raw format: one tweet per line, tab-separated: text \t OFF|NOT_OFF \t HS|NOT_HS
(newlines inside tweets are encoded as <LF>; users and links are already masked as @USER / URL).
"""
import argparse, json, csv
from pathlib import Path
import pandas as pd
from clean_data import clean_light, normalize_ar, dedup_key


def read_osact(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f.read().splitlines(), 1):
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            rows.append({"id": i, "text_raw": parts[0], "off": parts[1], "hs": parts[2]})
    return pd.DataFrame(rows)


def prepare(df: pd.DataFrame, name: str, log: dict) -> pd.DataFrame:
    step = log.setdefault(name, {"raw": len(df)})
    t = df.text_raw.str.replace("<LF>", " ", regex=False)       # encoded newlines
    t = t.str.replace("RT @USER:", " ", regex=False)             # retweet prefix carries no content
    t = t.str.replace("@USER", " USER ", regex=False)
    t = t.str.replace("…", " ", regex=False)                     # truncation marker of retweets
    df["text_clean"] = t.map(clean_light)
    df["text_norm"] = df.text_clean.map(normalize_ar)
    df["_key"] = df.text_raw.map(dedup_key)

    n = len(df); df = df[df._key.str.replace("USER", "").str.replace("URL", "").str.strip() != ""]
    step["dropped_empty_after_cleaning"] = n - len(df)
    n = len(df); df = df.drop_duplicates("_key", keep="first")
    step["dropped_duplicates_within_split"] = n - len(df)

    df["label_off"] = (df.off == "OFF").map({True: "offensive", False: "not_offensive"})
    df["label_hs"] = (df.hs == "HS").map({True: "hate", False: "not_hate"})
    df["n_words"] = df.text_clean.str.split().str.len()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/osact2020")
    ap.add_argument("--out", default="data/clean/osact2020")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out); out.mkdir(parents=True, exist_ok=True)

    log = {}
    tr = prepare(read_osact(raw / "OSACT2020-train.txt"), "train", log)
    dv = prepare(read_osact(raw / "OSACT2020-dev.txt"), "dev", log)

    n = len(tr); tr = tr[~tr._key.isin(set(dv._key))]
    log["train"]["dropped_leakage_with_dev"] = n - len(tr)

    cols = ["id", "text_clean", "text_norm", "label_off", "label_hs", "n_words"]
    for k, df in {"train": tr, "dev": dv}.items():
        log[k]["final"] = len(df)
        log[k]["offensive_rate"] = round((df.label_off == "offensive").mean(), 3)
        log[k]["hate_rate"] = round((df.label_hs == "hate").mean(), 3)
        df[cols].to_csv(out / f"{k}.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    (out / "cleaning_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
