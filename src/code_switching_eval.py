"""
IS661 Track 6 - code-switching slice (RQ2), no GPU needed.

Finds test items that contain BOTH Arabic and Latin letters (after removing the
USER / URL / PHONE placeholders) and compares TF-IDF+LR and MARBERTv2 (3 seeds)
on that slice vs the rest of the full test set. Uses the saved full-test predictions.

Usage (from src/):  python code_switching_eval.py
Output: results/tables/T9_code_switching.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SEEDS = [42, 43, 44]


def mixed_script(text):
    t = text.fillna("").str.replace(r"\b(USER|URL|PHONE)\b", "", regex=True)
    return t.str.contains(r"[A-Za-z]") & t.str.contains(r"[؀-ۿ]")


def stats(y, p):
    y, p = np.asarray(y), np.asarray(p)
    safe, harm = y == 0, y == 1
    return {"macro_f1": f1_score(y, p, average="macro"),
            "safe_recall": (p[safe] == 0).mean() if safe.any() else np.nan,
            "harmful_recall": (p[harm] == 1).mean() if harm.any() else np.nan}


rows = []
for ds in ["ArGuard", "OSACT2022"]:
    tf = pd.read_csv(R / "baseline" / f"predictions_train-{ds}_test-{ds}.csv")
    ms = [pd.read_csv(R / "marbertv2" / f"predictions_train-{ds}_test-{ds}_seed-{s}.csv") for s in SEEDS]
    for part in ["mixed-script", "rest"]:
        k = mixed_script(tf.text_clean)
        k = k if part == "mixed-script" else ~k
        base = {"dataset": ds, "slice": part, "n": int(k.sum()),
                "n_harmful": int(tf.y[k].sum()), "harmful_share": round(tf.y[k].mean(), 3)}
        s = stats(tf.y[k], tf.pred[k])
        rows.append({**base, "model": "TF-IDF+LR", **{m: round(v, 3) for m, v in s.items()}})
        per = []
        for m in ms:
            km = mixed_script(m.text_clean)
            km = km if part == "mixed-script" else ~km
            per.append(stats(m.y[km], m.pred[km]))
        out = {}
        for key in ["macro_f1", "safe_recall", "harmful_recall"]:
            v = [x[key] for x in per]
            out[key] = f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"
        rows.append({**base, "model": "MARBERTv2 (3 seeds)", **out})

res = pd.DataFrame(rows)
(R / "tables").mkdir(parents=True, exist_ok=True)
res.to_csv(R / "tables" / "T9_code_switching.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(res.to_string(index=False))
