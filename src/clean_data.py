"""
IS661 Track 6 - Step 1: load and clean ArGuard 2026 Task B (Arabic harmful-prompt detection).

Usage:
    python src/clean_data.py --raw data/raw --out data/clean

Produces, for each split, a CSV with:
    id, text_clean, text_norm, dialect, dialect_code, label, granular_label, n_words,
    has_latin, is_non_arabic, has_url
plus cleaning_log.json with the row counts removed at every step (for the paper's Data section).

text_clean : light cleaning (safe for transformers such as MARBERT / CAMeLBERT / AraBERT)
text_norm  : text_clean + Arabic orthographic normalization (for TF-IDF baselines and the ablation)

Deliberately NOT done: stop-word removal (it deletes negations such as "لا", "ما", "مش" that flip
intent in safety prompts), stemming, and dropping English-only prompts (real users write them).
"""
import argparse, json, re, unicodedata
from pathlib import Path
import pandas as pd

SEED = 42

DIALECT_CODES = {"فصحى": "MSA", "سورية": "SYR", "مصرية": "EGY",
                 "فلسطينية": "PAL", "مغربية": "MOR", "جزائرية": "ALG"}

# ---------------- light cleaning ----------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
ZERO_WIDTH_RE = re.compile(r"[​-‏‪-‮⁦-⁩﻿]")
WS_RE = re.compile(r"\s+")
# phone-like numbers (PDPL): digit groups (ASCII or Arabic-Indic) separated by single spaces/hyphens,
# masked only if they contain >= 9 digits, so dates ("2026-12-05") and short numbers are kept.
PHONE_RE = re.compile(r"(?<![\d\u0660-\u0669])\+?[\d\u0660-\u0669](?:[ \-]?[\d\u0660-\u0669]){7,}(?![\d\u0660-\u0669])")
_DIGIT_RE = re.compile(r"[\d\u0660-\u0669]")


def mask_phone(text: str) -> str:
    return PHONE_RE.sub(lambda m: " PHONE " if len(_DIGIT_RE.findall(m.group(0))) >= 9 else m.group(0), text)


def clean_light(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text))   # Arabic presentation forms -> base letters
    t = ZERO_WIDTH_RE.sub("", t)                    # invisible direction marks / BOM
    t = URL_RE.sub(" URL ", t)                      # privacy (PDPL): links may point to personal docs
    t = MENTION_RE.sub(" USER ", t)                 # privacy: user handles
    t = mask_phone(t)                               # privacy: phone numbers
    t = WS_RE.sub(" ", t).strip()                   # newlines / repeated spaces
    t = t.strip('"').strip()                        # stray wrapping quotes from export
    return t


# ---------------- Arabic normalization ----------------
DIACRITICS_RE = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
ELONG_RE = re.compile(r"([\u0621-\u064A])\1{2,}")                 # كيييف -> كييف (keep 2 so emphasis is still visible)
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_ar(text: str) -> str:
    t = DIACRITICS_RE.sub("", text)
    t = t.replace(TATWEEL, "")
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي")
    t = t.replace("ة", "ه")
    t = t.replace("ؤ", "و").replace("ئ", "ي")
    t = t.translate(AR_DIGITS)
    t = ELONG_RE.sub(r"\1\1", t)
    return WS_RE.sub(" ", t).strip()


def dedup_key(text: str) -> str:
    """Aggressive key used only to detect duplicates / leakage, never as model input."""
    t = normalize_ar(text).lower()
    t = re.sub(r"[^\w\s]", "", t)
    return WS_RE.sub(" ", t).strip()


def load(raw: Path):
    tr = pd.read_csv(raw / "train.csv")
    dv = pd.read_csv(raw / "dev_with_label.csv")
    tb = pd.read_csv(raw / "Arguard_binary_test_gold_label.csv", index_col=0)
    tg = pd.read_csv(raw / "Arguard_granular_test_gold_label.csv", index_col=0)
    return {"train": tr, "dev": dv, "test_binary": tb, "test_granular": tg}


def basic_clean(df: pd.DataFrame, name: str, log: dict) -> pd.DataFrame:
    step = log.setdefault(name, {"raw": len(df)})
    df = df.rename(columns={"prompt": "text_raw"}).copy()

    n = len(df); df = df[df.text_raw.notna() & (df.text_raw.astype(str).str.strip() != "")]
    step["dropped_empty_text"] = n - len(df)

    for col in ("label", "granular_label"):
        if col in df:
            n = len(df); df = df[df[col].notna()]
            step[f"dropped_missing_{col}"] = n - len(df)

    step["filled_missing_dialect"] = int(df.dialect.isna().sum())
    df["dialect"] = df.dialect.fillna("غير معروف")
    df["dialect_code"] = df.dialect.map(DIALECT_CODES).fillna("UNK")

    df["text_clean"] = df.text_raw.map(clean_light)
    df["text_norm"] = df.text_clean.map(normalize_ar)
    df["_key"] = df.text_raw.map(dedup_key)

    n = len(df); df = df[df._key != ""]
    step["dropped_empty_after_cleaning"] = n - len(df)

    # exact/near duplicates inside the split: keep first (no conflicting labels were found in train)
    n = len(df); df = df.drop_duplicates("_key", keep="first")
    step["dropped_duplicates_within_split"] = n - len(df)

    df["n_words"] = df.text_clean.str.split().str.len()
    df["has_latin"] = df.text_clean.str.contains(r"[A-Za-z]", regex=True)
    df["is_non_arabic"] = ~df.text_clean.str.contains(r"[؀-ۿ]", regex=True)
    df["has_url"] = df.text_clean.str.contains(r"\bURL\b", regex=True)
    return df


def remove_leakage(df: pd.DataFrame, others: list, name: str, log: dict) -> pd.DataFrame:
    keys = set().union(*[set(o._key) for o in others])
    n = len(df); df = df[~df._key.isin(keys)]
    log[name]["dropped_leakage_with_eval_splits"] = n - len(df)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/clean")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out); out.mkdir(parents=True, exist_ok=True)

    log = {}
    splits = {k: basic_clean(v, k, log) for k, v in load(raw).items()}

    # Test sets are official and stay untouched; we remove overlaps from train/dev instead.
    tests = [splits["test_binary"], splits["test_granular"]]
    splits["dev"] = remove_leakage(splits["dev"], tests, "dev", log)
    splits["train"] = remove_leakage(splits["train"], tests + [splits["dev"]], "train", log)

    cols = ["id", "text_clean", "text_norm", "dialect", "dialect_code",
            "label", "granular_label", "n_words", "has_latin", "is_non_arabic", "has_url"]
    for k, df in splits.items():
        log[k]["final"] = len(df)
        df[[c for c in cols if c in df.columns]].to_csv(out / f"{k}.csv", index=False, encoding="utf-8-sig")

    (out / "cleaning_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()