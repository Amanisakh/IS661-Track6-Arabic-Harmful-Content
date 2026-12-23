"""
IS661 Track 6 - Step 3: fine-tune an Arabic transformer (default: MARBERTv2) for harmful-content detection.

Same binary task, same splits and same metric as the TF-IDF baseline (src/baseline_tfidf.py):
    ArGuard   : unsafe    -> 1      OSACT 2022: offensive -> 1
Protocol:
    - train on one dataset's train split, pick the best epoch on that dataset's dev split (macro-F1)
    - evaluate the best checkpoint on BOTH test sets (in-dataset + cross-dataset, RQ1)
    - repeat for several random seeds and report mean ± std
    - class-weighted loss, as in the baseline (class_weight="balanced")
Input text: text_clean (light cleaning; the transformer has its own tokenizer, no Arabic normalisation).

Usage (needs a GPU, e.g. Google Colab):
    python src/finetune_transformer.py --train ArGuard --seeds 42 43 44
    python src/finetune_transformer.py --train OSACT2022 --seeds 42 43 44
    python src/finetune_transformer.py --summarise            # combine all runs into summary tables
Quick test on a few hundred examples:
    python src/finetune_transformer.py --train ArGuard --seeds 42 --epochs 1 --limit 300
"""
import argparse, copy, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["ArGuard", "OSACT2022"]


# ----------------------------------------------------------------------------- data (no torch needed)
def load_data(limit=None):
    d = ROOT / "data" / "clean"
    ag = {s: pd.read_csv(d / f) for s, f in [("train", "train.csv"), ("dev", "dev.csv"), ("test", "test_binary.csv")]}
    for df in ag.values():
        df["y"] = (df["label"] == "unsafe").astype(int)
    os_ = {s: pd.read_csv(d / "osact2022" / f"{s}.csv") for s in ["train", "dev", "test"]}
    for df in os_.values():
        df["y"] = (df["label_off"] == "offensive").astype(int)
    data = {"ArGuard": ag, "OSACT2022": os_}
    if limit:  # stratified-ish small sample, only for quick tests
        for D in data.values():
            for s in D:
                D[s] = pd.concat([g.sample(min(len(g), limit // 2), random_state=0)
                                  for _, g in D[s].groupby("y")]).reset_index(drop=True)
    return data


def scores(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"macro_f1": f1_score(y, p, average="macro"), "acc": accuracy_score(y, p),
            "macro_p": precision_score(y, p, average="macro", zero_division=0),
            "macro_r": recall_score(y, p, average="macro", zero_division=0),
            "f1_harmful": f1_score(y, p, pos_label=1, zero_division=0), "pred_harmful_rate": float(np.mean(p)),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def record_run(out, model_tag, src, seed, best, data, predict_fn, text_col="text_clean"):
    """Evaluate one trained model on every test set; write predictions; return result rows + per-dialect rows."""
    rows, dial = [], []
    for tgt, T in data.items():
        te = T["test"].copy()
        t0 = time.time()
        prob = predict_fn(te[text_col].tolist())
        sec = time.time() - t0
        te["prob_harmful"] = prob
        te["pred"] = (prob >= 0.5).astype(int)
        keep = [c for c in ["id", "text_clean", "dialect_code", "y", "pred", "prob_harmful"] if c in te]
        te[keep].to_csv(out / f"predictions_train-{src}_test-{tgt}_seed-{seed}.csv", index=False, encoding="utf-8-sig")
        rows.append({"model": model_tag, "train": src, "test": tgt,
                     "setting": "in-dataset" if src == tgt else "cross-dataset", "seed": seed,
                     "best_epoch": best["epoch"], "dev_macro_f1": best["dev_f1"],
                     **scores(te.y.values, te.pred.values), "ms_per_1k": 1000 * sec / len(te) * 1000})
        if "dialect_code" in te:
            for dc, g in te.groupby("dialect_code"):
                dial.append({"model": model_tag, "train": src, "seed": seed, "dialect": dc, "n": len(g),
                             "macro_f1": f1_score(g.y, g.pred, average="macro"), "acc": accuracy_score(g.y, g.pred)})
    return rows, dial


def summarise(out):
    """Combine every runs_*.csv into mean ± std tables (one line per train/test pair)."""
    runs = pd.concat([pd.read_csv(f) for f in sorted(out.glob("runs_train-*.csv"))], ignore_index=True)
    dial = pd.concat([pd.read_csv(f) for f in sorted(out.glob("per_dialect_train-*.csv"))], ignore_index=True)
    metrics = ["dev_macro_f1", "macro_f1", "acc", "f1_harmful", "pred_harmful_rate", "ms_per_1k"]
    g = runs.groupby(["model", "train", "test", "setting"])
    summ = g[metrics].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ.insert(0, "n_seeds", g.size())
    summ = summ.reset_index()
    summ["macro_f1 (mean ± std)"] = summ.apply(lambda r: f"{r.macro_f1_mean:.3f} ± {r.macro_f1_std:.3f}", axis=1)
    summ.round(4).to_csv(out / "summary.csv", index=False)
    dsum = dial.groupby(["model", "train", "dialect"]).agg(n=("n", "first"), macro_f1_mean=("macro_f1", "mean"),
                                                            macro_f1_std=("macro_f1", "std")).reset_index()
    dsum.round(4).to_csv(out / "per_dialect_summary.csv", index=False)
    return summ, dsum


# ----------------------------------------------------------------------------- model (needs torch + transformers)
def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def train_one(args, data, src, seed, out):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

    set_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(dev)

    def batches(texts, labels=None, shuffle=False):
        idx = list(range(len(texts)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), args.bs):
            j = idx[i:i + args.bs]
            enc = tok([texts[k] for k in j], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}
            yield enc, (torch.tensor([labels[k] for k in j], device=dev) if labels is not None else None)

    @torch.no_grad()
    def predict_fn(texts):
        model.eval()
        probs = []
        for enc, _ in batches(texts):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
            probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(probs)

    tr, dv = data[src]["train"], data[src]["dev"]
    xtr, ytr = tr[args.text].tolist(), tr.y.tolist()
    counts = np.bincount(ytr, minlength=2)
    w = torch.tensor(len(ytr) / (2 * counts), dtype=torch.float, device=dev)     # "balanced" class weights
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(xtr) + args.bs - 1) // args.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(dev.type, enabled=use_amp)

    best = {"dev_f1": -1, "epoch": 0, "state": None}
    log = []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); total = 0.0; n = 0
        for enc, yb in batches(xtr, ytr, shuffle=True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**enc).logits
            loss = loss_fn(logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(yb); n += len(yb)
        p_dev = (predict_fn(dv[args.text].tolist()) >= 0.5).astype(int)
        f = f1_score(dv.y, p_dev, average="macro")
        log.append({"epoch": ep, "train_loss": total / n, "dev_macro_f1": f, "minutes": (time.time() - t0) / 60})
        print(f"  [{src} seed={seed}] epoch {ep}: loss={total / n:.4f} dev macro-F1={f:.4f} ({log[-1]['minutes']:.1f} min)", flush=True)
        if f > best["dev_f1"]:
            best = {"dev_f1": f, "epoch": ep, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])          # keep the best epoch according to dev
    pd.DataFrame(log).to_csv(out / f"trainlog_train-{src}_seed-{seed}.csv", index=False)
    if args.robustness:                           # step 5: score the perturbed subsets + the dev subset
        import robustness_eval as RE
        for pert, df in RE.robustness_files(src).items():
            prob = predict_fn(df.text_clean.fillna("").tolist())
            RE.save_pred(args.tag, src, pert, df, prob >= 0.5, prob, seed)
        dids = pd.read_csv(ROOT / "data" / "subsets" / f"{src}_dev_ids.csv")["id"]
        dsub = data[src]["dev"].set_index("id").loc[dids].reset_index()
        pd.DataFrame({"id": dsub.id, "y": dsub.y, "prob": predict_fn(dsub[args.text].tolist())}).to_csv(
            RE.OUT / f"dev_{args.tag}_{src}_seed-{seed}.csv", index=False)
        print(f"  [{src} seed={seed}] robustness files scored", flush=True)
    rows, dial = record_run(out, args.tag, src, seed, best, data, predict_fn, args.text)
    del model; torch.cuda.empty_cache()
    return rows, dial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="UBC-NLP/MARBERTv2")
    ap.add_argument("--tag", default="MARBERTv2", help="short name used in result tables")
    ap.add_argument("--train", choices=DATASETS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--text", default="text_clean")
    ap.add_argument("--limit", type=int, default=None, help="use a small sample (quick test only)")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--robustness", action="store_true", help="step 5: retrain and score data/robustness/ files")
    args = ap.parse_args()

    out = ROOT / "results" / args.tag.lower() / ("quicktest" if args.limit else "robustness_run" if args.robustness else "")
    out.mkdir(parents=True, exist_ok=True)
    if args.summarise:
        summ, dsum = summarise(out)
        print(summ[["train", "test", "n_seeds", "dev_macro_f1_mean", "macro_f1 (mean ± std)", "pred_harmful_rate_mean"]].to_string(index=False))
        print(dsum.to_string(index=False))
        return

    data = load_data(args.limit)
    (out / f"config_train-{args.train}.json").write_text(json.dumps(vars(args), indent=2))
    all_rows, all_dial = [], []
    for seed in args.seeds:
        rows, dial = train_one(args, data, args.train, seed, out)
        all_rows += rows; all_dial += dial
        # save after every seed, so a Colab disconnect does not lose finished runs
        pd.DataFrame(all_rows).round(4).to_csv(out / f"runs_train-{args.train}.csv", index=False)
        pd.DataFrame(all_dial).round(4).to_csv(out / f"per_dialect_train-{args.train}.csv", index=False)
    print(pd.DataFrame(all_rows)[["train", "test", "seed", "best_epoch", "dev_macro_f1", "macro_f1"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
