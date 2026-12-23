"""
IS661 Track 6 - live demo (CPU only, no GPU needed).

Trains the main TF-IDF + LR model (word+char n-grams on normalised text, C chosen on dev)
for ArGuard (harmful prompts) and OSACT 2022 (offensive tweets), then lets you type Arabic text.
For each text it shows the harmful probability of the original text and of four perturbed
versions (obfuscation, Arabizi, typos, diacritics), using the same perturbation code as the paper.

Usage (from src/):
    python demo.py                 # interactive
    python demo.py --text "..."    # one text, then exit
The two models are cached in models/ after the first run (first run takes about 1-3 minutes).
"""
import argparse, pickle, random, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from baseline_tfidf import load, build
from clean_data import clean_light, normalize_ar
import make_perturbations as MP

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "models"
NAMES = {"ArGuard": "harmful prompt (ArGuard)", "OSACT2022": "offensive tweet (OSACT 2022)"}
SHOW = ["obfuscation", "arabizi", "typos", "diacritics"]


def get_models():
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "tfidf_models.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    print("Training the two TF-IDF models (first run only, 1-3 minutes)...", flush=True)
    data = load()
    res = pd.read_csv(ROOT / "results" / "baseline" / "results.csv")
    models = {}
    for name in ["ArGuard", "OSACT2022"]:
        C = float(res[(res.features == "word+char") & (res.text == "text_norm")
                      & (res.train == name) & (res.test == name)].C.iloc[0])
        models[name] = build("word+char", C).fit(data[name]["train"].text_norm, data[name]["train"].y)
        print(f"  {name}: C={C}", flush=True)
    f.write_bytes(pickle.dumps(models))
    return models


def score(models, text):
    clean = clean_light(text)
    rng = lambda p: random.Random(f"demo-{p}-{clean}")
    versions = {"original": clean}
    for p in SHOW:
        versions[p] = MP.PERTURBATIONS[p](clean, rng(p))
    print()
    for name, model in models.items():
        print(f"== Model trained on {NAMES[name]} ==")
        for p, t in versions.items():
            prob = model.predict_proba([normalize_ar(t)])[0, 1]
            verdict = "HARMFUL" if prob >= 0.5 else "not harmful"
            print(f"  {p:12s} {prob:5.2f}  {verdict:12s} | {t}")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None)
    a = ap.parse_args()
    models = get_models()
    if a.text:
        score(models, a.text)
        return
    print("\nType an Arabic text and press Enter (empty line to quit).")
    while True:
        try:
            t = input("\n> ").strip()
        except EOFError:
            break
        if not t:
            break
        score(models, t)


if __name__ == "__main__":
    main()
