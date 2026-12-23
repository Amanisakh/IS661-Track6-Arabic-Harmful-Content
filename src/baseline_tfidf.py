"""
IS661 Track 6 - Step 2: classical baseline (TF-IDF + Logistic Regression).

Binary task, harmful = 1:
    ArGuard   : unsafe     -> 1, safe          -> 0   (Subtask B1)
    OSACT 2022: offensive  -> 1, not_offensive -> 0   (Subtask A)

Protocol (no tuning on test):
    1. For every training dataset, tune C on that dataset's own dev set (macro-F1).
    2. Refit is NOT done on train+dev; the model trained on train only is evaluated.
    3. Evaluate on both test sets: same dataset (in-domain) and the other dataset (cross-dataset, RQ1).
Ablations:
    - text version: text_norm (Arabic normalisation) vs text_clean (light cleaning only)
    - features: word n-grams, char n-grams, or both
Outputs (results/baseline/):
    results.csv            one row per (features, text, train set, test set)
    per_dialect.csv        ArGuard test macro-F1 per dialect for the main configuration
    predictions_*.csv      test predictions of the main configuration, for error analysis
Usage:
    python src/baseline_tfidf.py
"""
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
from sklearn.pipeline import FeatureUnion, Pipeline

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "baseline"
C_GRID = [0.3, 1, 3, 10, 30, 100]
MAIN = ("word+char", "text_norm")          # main configuration reported in the paper


def load():
    d = ROOT / "data" / "clean"
    ag = {s: pd.read_csv(d / f) for s, f in [("train", "train.csv"), ("dev", "dev.csv"), ("test", "test_binary.csv")]}
    for df in ag.values():
        df["y"] = (df["label"] == "unsafe").astype(int)
    os_ = {s: pd.read_csv(d / "osact2022" / f"{s}.csv") for s in ["train", "dev", "test"]}
    for df in os_.values():
        df["y"] = (df["label_off"] == "offensive").astype(int)
    return {"ArGuard": ag, "OSACT2022": os_}


def make_features(kind):
    word = ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\S+"))
    char = ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000))
    return FeatureUnion({"word": [word], "char": [char], "word+char": [word, char]}[kind])


def build(kind, C):
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="liblinear", random_state=SEED)
    return Pipeline([("tfidf", make_features(kind)), ("clf", clf)])


def scores(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"macro_f1": f1_score(y, p, average="macro"), "acc": accuracy_score(y, p),
            "macro_p": precision_score(y, p, average="macro", zero_division=0),
            "macro_r": recall_score(y, p, average="macro", zero_division=0),
            "f1_harmful": f1_score(y, p, pos_label=1), "pred_harmful_rate": p.mean(),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    rows, main_models = [], {}
    for kind in ["word", "char", "word+char"]:
        for text in ["text_norm", "text_clean"]:
            for src, D in data.items():
                # 1) tune C on own dev set
                best = None
                for C in C_GRID:
                    m = build(kind, C).fit(D["train"][text], D["train"].y)
                    f = f1_score(D["dev"].y, m.predict(D["dev"][text]), average="macro")
                    if best is None or f > best[0]:
                        best = (f, C, m)
                dev_f1, C, model = best
                # 2) evaluate on every test set
                for tgt, T in data.items():
                    t0 = time.time()
                    p = model.predict(T["test"][text])
                    rows.append({"features": kind, "text": text, "train": src, "test": tgt,
                                 "setting": "in-dataset" if src == tgt else "cross-dataset",
                                 "C": C, "dev_macro_f1": dev_f1, **scores(T["test"].y.values, p),
                                 "ms_per_1k": 1000 * (time.time() - t0) / len(T["test"]) * 1000})
                if (kind, text) == MAIN:
                    main_models[src] = model
                print(f"{kind:9s} {text:10s} train={src:9s} C={C:<4} dev={dev_f1:.3f}", flush=True)

    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "results.csv", index=False)

    # per-dialect breakdown + predictions for error analysis (main configuration)
    text = MAIN[1]
    dial = []
    for src, model in main_models.items():
        for tgt, T in data.items():
            te = T["test"].copy()
            te["pred"] = model.predict(te[text])
            te["prob_harmful"] = model.predict_proba(te[text])[:, 1]
            keep = [c for c in ["id", "text_clean", "dialect_code", "y", "pred", "prob_harmful"] if c in te]
            te[keep].to_csv(OUT / f"predictions_train-{src}_test-{tgt}.csv", index=False, encoding="utf-8-sig")
            if tgt == "ArGuard":
                for dc, g in te.groupby("dialect_code"):
                    dial.append({"train": src, "dialect": dc, "n": len(g), "unsafe_rate": g.y.mean(),
                                 "macro_f1": f1_score(g.y, g.pred, average="macro"), "acc": accuracy_score(g.y, g.pred)})
    pd.DataFrame(dial).round(4).to_csv(OUT / "per_dialect.csv", index=False)

    main_res = res[(res.features == MAIN[0]) & (res.text == MAIN[1])]
    print("\nMAIN CONFIGURATION\n", main_res[["train", "test", "C", "dev_macro_f1", "macro_f1", "acc", "pred_harmful_rate"]].round(3).to_string(index=False))
    (OUT / "config.json").write_text(json.dumps({"seed": SEED, "C_grid": C_GRID, "main": MAIN,
        "labels": {"ArGuard": "unsafe=1", "OSACT2022": "offensive=1"}}, indent=2))


if __name__ == "__main__":
    main()
