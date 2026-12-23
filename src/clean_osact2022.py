"""
IS661 Track 6 - Step 1c: load and clean OSACT 2022 (OSACT5) Arabic offensive / hate-speech tweets.
Same cleaning functions as clean_data.py (ArGuard) so every dataset is processed identically.

Usage:
    python src/clean_osact2022.py --raw data/raw/osact2022 --out data/clean/osact2022

Raw files (from the shared-task page, test gold labels released after the competition):
    OSACT2022-sharedTask-train.txt / -dev.txt : id \t text \t OFF \t HS(type) \t VLG \t VIO
    OSACT2022-sharedTask-test-tweets.txt      : id \t text
    OSACT2022-sharedTask-test-task{A,B,C}-gold-labels.txt : one label per line, same order as test tweets
Note: the released test labels cover OFF (A), HS (B) and HS type (C) only; VLG / VIO are not available for test.
"""
import argparse, json, re
from pathlib import Path
import pandas as pd
from clean_data import clean_light, normalize_ar, dedup_key

HS_TYPES = {"HS1": "race_ethnicity_nationality", "HS2": "religion", "HS3": "ideology",
            "HS4": "disability", "HS5": "social_class", "HS6": "gender"}
RT_RE = re.compile(r"^\s*RT\s+@USER:?\s*")


def read_lines(p: Path):
    return open(p, encoding="utf-8-sig").read().splitlines()


def read_labelled(p: Path) -> pd.DataFrame:
    rows = [l.split("\t") for l in read_lines(p)]
    df = pd.DataFrame(rows, columns=["id", "text_raw", "off", "hs_type", "vlg", "vio"])
    df["hs"] = df.hs_type.where(df.hs_type == "NOT_HS", "HS")
    return df


def read_test(raw: Path) -> pd.DataFrame:
    rows = [l.split("\t") for l in read_lines(raw / "OSACT2022-sharedTask-test-tweets.txt")]
    df = pd.DataFrame(rows, columns=["id", "text_raw"])
    a, b, c = (read_lines(raw / f"OSACT2022-sharedTask-test-task{t}-gold-labels.txt") for t in "ABC")
    assert len(a) == len(b) == len(c) == len(df), "label files and test tweets differ in length"
    df["off"], df["hs"], df["hs_type"] = a, b, c
    df["vlg"], df["vio"] = pd.NA, pd.NA
    return df


def prepare(df: pd.DataFrame, name: str, log: dict) -> pd.DataFrame:
    step = log.setdefault(name, {"raw": len(df)})
    # sanity: task B and task C must agree (HS <=> HS1..HS6)
    step["inconsistent_hs_labels"] = int(((df.hs == "HS") != df.hs_type.str.startswith("HS")).sum())

    t = df.text_raw.str.replace("<LF>", " ", regex=False)
    t = t.map(lambda s: RT_RE.sub(" ", s))                     # retweet prefix
    t = t.str.replace("@USER", " USER ", regex=False)
    t = t.str.replace("…", " ", regex=False)                   # truncation marker
    t = t.str.replace("&gt;", ">", regex=False).str.replace("&lt;", "<", regex=False).str.replace("&amp;", "&", regex=False)
    df["text_clean"] = t.map(clean_light)
    df["text_norm"] = df.text_clean.map(normalize_ar)
    df["_key"] = df.text_raw.str.replace("<LF>", " ").map(dedup_key)

    n = len(df); df = df[df._key.str.replace("USER", "").str.replace("URL", "").str.strip() != ""]
    step["dropped_empty_after_cleaning"] = n - len(df)
    n = len(df); df = df.drop_duplicates("_key", keep="first")
    step["dropped_duplicates_within_split"] = n - len(df)

    df["label_off"] = df.off.map({"OFF": "offensive", "NOT_OFF": "not_offensive"})
    df["label_hs"] = df.hs.map({"HS": "hate", "NOT_HS": "not_hate"})
    df["hs_type"] = df.hs_type.map(HS_TYPES).fillna("none")
    df["vulgar"] = df.vlg.map({"VLG": 1, "NOT_VLG": 0})
    df["violence"] = df.vio.map({"VIO": 1, "NOT_VIO": 0})
    df["n_words"] = df.text_clean.str.split().str.len()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/osact2022")
    ap.add_argument("--out", default="data/clean/osact2022")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out); out.mkdir(parents=True, exist_ok=True)

    log = {}
    sp = {"train": prepare(read_labelled(raw / "OSACT2022-sharedTask-train.txt"), "train", log),
          "dev": prepare(read_labelled(raw / "OSACT2022-sharedTask-dev.txt"), "dev", log),
          "test": prepare(read_test(raw), "test", log)}

    # official test untouched; remove overlaps from dev, then from train
    n = len(sp["dev"]); sp["dev"] = sp["dev"][~sp["dev"]._key.isin(set(sp["test"]._key))]
    log["dev"]["dropped_leakage_with_test"] = n - len(sp["dev"])
    keys = set(sp["test"]._key) | set(sp["dev"]._key)
    n = len(sp["train"]); sp["train"] = sp["train"][~sp["train"]._key.isin(keys)]
    log["train"]["dropped_leakage_with_dev_test"] = n - len(sp["train"])

    cols = ["id", "text_clean", "text_norm", "label_off", "label_hs", "hs_type",
            "vulgar", "violence", "n_words"]
    for k, df in sp.items():
        log[k]["final"] = len(df)
        log[k]["offensive_rate"] = round((df.label_off == "offensive").mean(), 3)
        log[k]["hate_rate"] = round((df.label_hs == "hate").mean(), 3)
        log[k]["hs_type_counts"] = df.hs_type.value_counts().to_dict()
        df[cols].to_csv(out / f"{k}.csv", index=False, encoding="utf-8-sig")
    (out / "cleaning_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
