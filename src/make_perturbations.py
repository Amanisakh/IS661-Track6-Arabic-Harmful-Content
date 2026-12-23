"""
IS661 Track 6 - Step 5a: build the robustness (perturbation) test set for RQ2.

Starts from the fixed 1,000-text test subsets (data/subsets/*_test_ids.csv) so every model,
including the LLM, is scored on the same texts. Each perturbation keeps the meaning and the label,
and changes only the surface form, the way real users write to dodge filters or by accident.

Perturbations (applied to Arabic words only; RATE = share of Arabic words changed, at least one word):
    diacritics  : random short vowels / shadda / sukun on about half of all Arabic letters
    elongation  : tatweel inserted inside words (حـــمار) or a letter repeated (حمممار)
    obfuscation : separators between letters (ح.م.ا.ر , ح*م*ا*ر , ح-م-ا-ر)
    arabizi     : words written in Latin letters + digits (حمار -> 7mar, عيب -> 3eb)
    typos       : one random edit per word (swap two letters, delete one, double one)
    emoji       : ArGuard -> one emoji appended (tweets always have one);
                  OSACT   -> every emoji removed (tests reliance on the emoji artefact)
Every random choice uses a generator seeded with SEED + text id, so the set is identical on every run.
Output: data/robustness/<dataset>_<perturbation>.csv  (id, text_clean, text_norm, y, dialect_code if any)

Usage: python src/make_perturbations.py
"""
import random, re
from pathlib import Path
import pandas as pd
from clean_data import normalize_ar

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "robustness"
SEED, RATE = 42, 0.3
AR_WORD = re.compile(r"^[ء-ي]{2,}$")
HARAKAT = ["َ", "ُ", "ِ", "ْ", "َّ", "ً"]
TATWEEL = "ـ"
NON_JOINING = set("اأإآدذرزوؤءة")            # letters that do not connect to the next one (tatweel looks wrong after them)
EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF☀-➿️‍]+")
EMOJIS = ["😂", "😡", "🙂", "😷", "👊", "🔪", "🤢", "💔"]
ARABIZI = {"ا": "a", "أ": "2", "إ": "2", "آ": "2a", "ء": "2", "ؤ": "2", "ئ": "2", "ب": "b", "ت": "t", "ث": "th",
           "ج": "j", "ح": "7", "خ": "5", "د": "d", "ذ": "th", "ر": "r", "ز": "z", "س": "s", "ش": "sh", "ص": "9",
           "ض": "d", "ط": "6", "ظ": "z", "ع": "3", "غ": "gh", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m",
           "ن": "n", "ه": "h", "ة": "a", "و": "w", "ي": "y", "ى": "a"}


def pick_words(tokens, rng, min_len=2):
    idx = [i for i, t in enumerate(tokens) if AR_WORD.match(t) and len(t) >= min_len]
    if not idx:
        return []
    k = max(1, round(RATE * len(idx)))
    return rng.sample(idx, min(k, len(idx)))


def diacritics(text, rng):
    return "".join(c + (rng.choice(HARAKAT) if "ء" <= c <= "ي" and rng.random() < 0.5 else "") for c in text)


def elongation(text, rng):
    tok = text.split()
    for i in pick_words(tok, rng, 3):
        w = tok[i]
        if rng.random() < 0.6:
            pos = [j for j in range(len(w) - 1) if w[j] not in NON_JOINING]
            if pos:
                j = rng.choice(pos)
                w = w[:j + 1] + TATWEEL * rng.randint(2, 4) + w[j + 1:]
        else:
            j = rng.randrange(len(w))
            w = w[:j + 1] + w[j] * rng.randint(2, 3) + w[j + 1:]
        tok[i] = w
    return " ".join(tok)


def obfuscation(text, rng):
    tok = text.split()
    for i in pick_words(tok, rng, 3):
        tok[i] = rng.choice([".", "*", "-"]).join(tok[i])
    return " ".join(tok)


def arabizi(text, rng):
    tok = text.split()
    for i in pick_words(tok, rng):
        tok[i] = "".join(ARABIZI.get(c, c) for c in tok[i])
    return " ".join(tok)


def typos(text, rng):
    tok = text.split()
    for i in pick_words(tok, rng, 3):
        w, j = tok[i], rng.randrange(len(tok[i]) - 1)
        op = rng.choice(["swap", "delete", "double"])
        tok[i] = (w[:j] + w[j + 1] + w[j] + w[j + 2:] if op == "swap" else
                  w[:j] + w[j + 1:] if op == "delete" else w[:j + 1] + w[j] + w[j + 1:])
    return " ".join(tok)


def emoji(text, rng, dataset):
    if dataset == "OSACT2022":
        return re.sub(r"\s+", " ", EMOJI_RE.sub(" ", text)).strip()
    return text + " " + rng.choice(EMOJIS)


PERTURBATIONS = {"diacritics": diacritics, "elongation": elongation, "obfuscation": obfuscation,
                 "arabizi": arabizi, "typos": typos, "emoji": emoji}


def load_subset(name):
    d = ROOT / "data" / "clean"
    df = pd.read_csv(d / "test_binary.csv") if name == "ArGuard" else pd.read_csv(d / "osact2022" / "test.csv")
    df["y"] = (df["label"] == "unsafe").astype(int) if name == "ArGuard" else (df["label_off"] == "offensive").astype(int)
    ids = pd.read_csv(ROOT / "data" / "subsets" / f"{name}_test_ids.csv")["id"]
    return df.set_index("id").loc[ids].reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text_clean", "text_norm", "y", "dialect_code"]
    for name in ["ArGuard", "OSACT2022"]:
        base = load_subset(name)
        base[[c for c in cols if c in base]].to_csv(OUT / f"{name}_original.csv", index=False, encoding="utf-8-sig")
        for pname, fn in PERTURBATIONS.items():
            df = base.copy()
            new = []
            for i, t in zip(df.id, df.text_clean):
                rng = random.Random(f"{SEED}-{name}-{pname}-{i}")
                new.append(fn(t, rng, name) if pname == "emoji" else fn(t, rng))
            df["text_clean"] = new
            df["text_norm"] = df.text_clean.map(normalize_ar)
            changed = (df.text_clean != base.text_clean).mean()
            df[[c for c in cols if c in df]].to_csv(OUT / f"{name}_{pname}.csv", index=False, encoding="utf-8-sig")
            print(f"{name:9s} {pname:12s} texts changed: {changed:.1%}")


if __name__ == "__main__":
    main()
