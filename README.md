# IS661 Track 6 — Harmful Content and LLM Safety in Arabic

Code, configuration files and results for the paper `Paper/Track6_Paper.pdf`. Data description and licences: `DATA_CARD.md`. Web demo: https://amanisakh.github.io/arabic-harmful-demo/ (local version: `python src/demo.py`).

## Data availability

The submitted ZIP contains the dataset files. The GitHub repository contains no dataset text: `data/raw/`, `data/clean/`, `data/robustness/` and `docs/Track6_Error_Analysis.xlsx` are left out, and the full prediction files in `results/` have no text column. `data/robustness/ArGuard_original.csv` is kept with ids, dialects and labels only, so `make_tables.py`, `make_extra_tables.py` and `ensemble_dev.py` run directly from the saved predictions. To run the pipeline from the repository, download the two datasets from the sources in `DATA_CARD.md` into `data/raw/`. `code_switching_eval.py` and `compute_kappa.py` need the files from the ZIP.

## Reproduce every table in the paper (CPU, about 15 minutes)

Run from `src/`, in this order; each step reads the output of the previous one.

```bash
cd src
python clean_data.py --raw ../data/raw --out ../data/clean
python clean_osact2022.py --raw ../data/raw/osact2022 --out ../data/clean/osact2022
python baseline_tfidf.py              # TF-IDF + LR, all ablation settings
python make_perturbations.py          # robustness test sets
python robustness_eval.py --tfidf     # TF-IDF on the perturbed sets
python code_switching_eval.py         # writes results/tables/T9_code_switching.csv
python clean_osact.py --raw ../data/raw/osact2020 --out ../data/clean/osact2020
python osact2020_transfer.py          # writes results/tables/T10_osact2020_transfer.csv
python make_tables.py                 # writes results/tables/T1-T8 (and T7 from the error workbook)
python make_extra_tables.py           # writes T11 (paper Table 5), T12 (paper Table 12) and T13 (ArGuard test blocks)
python compute_kappa.py               # inter-annotator agreement on the error categories
```

MARBERTv2 and ALLaM need a GPU and are not re-run by these commands; their saved predictions in `results/marbertv2/`, `results/llm/` and `results/robustness/` are used. To re-run them, see Steps 3-5 and the Colab notebooks.

The reported results come from one end-to-end run that started from `data/raw/` on Google Colab (NVIDIA Tesla T4, Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, bitsandbytes 0.50.2, scikit-learn 1.6.1; see `docs/ENVIRONMENT.txt`). The CPU commands above reproduce the cleaned data, every TF-IDF number and all tables exactly; they were also checked with scikit-learn 1.4.2. MARBERTv2 on OSACT 2022 can differ slightly between GPU runs (see Step 3).

## Step 1: Data loading and cleaning

**Source:** ArGuard 2026 shared task (ArabicNLP 2026), Track B: Textual Harmful Prompt Detection.
Repository: https://github.com/araieval/ArGuard-2026-tasks (`taskB/data`). Task site: https://araieval.github.io/ArGuard2026/taskB/

```bash
pip install pandas
python src/clean_data.py --raw data/raw --out data/clean
```

### Output columns
| column | meaning |
|---|---|
| `text_clean` | light cleaning: NFKC, invisible chars removed, URL→`URL`, @user→`USER`, whitespace fixed. **Use for transformers.** |
| `text_norm` | `text_clean` + diacritics/tatweel removed, أإآ→ا, ى→ي, ة→ه, ؤ→و, ئ→ي, Arabic digits→0-9, elongation capped at 2. **Use for TF-IDF; compare with `text_clean` as the ablation.** |
| `dialect`, `dialect_code` | MSA, SYR, EGY, PAL, MOR, ALG (UNK if missing) |
| `label` | safe / unsafe (B1) |
| `granular_label` | 7 harm domains (B2) |
| `has_latin`, `is_non_arabic`, `has_url` | flags for analysis |

Not done on purpose: stop-word removal (removes negations like لا / ما / مش that change intent), stemming, removing English-only prompts.

### Cleaning log (rows)
| split | raw | empty text | duplicates | leakage removed | final |
|---|---|---|---|---|---|
| train | 16,835 | 4 | 56 | 45 | **16,730** |
| dev | 2,405 | 0 | 2 | 3 | **2,400** |
| test_binary | 7,809 | 0 | 11 | – | **7,798** |
| test_granular | 5,979 | 0 | 9 | – | **5,970** |

Leakage = a train/dev prompt whose normalized form also appears in dev or test. Official test sets are never modified except for exact in-split duplicates. Missing dialect was filled as UNK (9 train, 2 dev).

## Second dataset: OSACT 2020 (OSACT4) offensive / hate-speech tweets

Used only as an extra test set for the TF-IDF models (`src/osact2020_transfer.py`). Files: `data/raw/osact2020/OSACT2020-train.txt` and `OSACT2020-dev.txt`.

```bash
cd src && python clean_osact.py --raw ../data/raw/osact2020 --out ../data/clean/osact2020
```

Same `clean_light` / `normalize_ar` functions as ArGuard, plus: `<LF>`→space, `RT @USER:` prefix removed, `…` truncation marker removed. Labels: `label_off` (offensive / not_offensive), `label_hs` (hate / not_hate).

| split | raw | duplicates | leakage (train∩dev) | final | offensive | hate |
|---|---|---|---|---|---|---|
| train | 7,000 | 27 | 4 | **6,969** | 20.2% | 5.2% |
| dev | 1,000 | 1 | – | **999** | 17.9% | 4.4% |

No text overlap with ArGuard. Note: almost every OSACT 2020 tweet contains the vocative "يا" (a collection artifact), tweets are ~19 words vs ~11 for ArGuard prompts, and the task differs (offensive tweets vs. harmful requests to an LLM).

## Main second dataset: OSACT 2022 (OSACT5) offensive / hate-speech tweets

Six files in `data/raw/osact2022/`: train, dev, test tweets, and test gold labels for subtasks A/B/C.

```bash
cd src && python clean_osact2022.py --raw ../data/raw/osact2022 --out ../data/clean/osact2022
```

Same cleaning functions as ArGuard, plus `<LF>`→space, `RT @USER` prefix removed, `…` removed, HTML entities (`&gt;` `&lt;` `&amp;`) decoded. Test tweets are joined with the three gold-label files by line order; task B and task C labels were checked for consistency (0 conflicts).

Columns: `label_off` (offensive / not_offensive), `label_hs` (hate / not_hate), `hs_type` (gender, race_ethnicity_nationality, ideology, social_class, religion, disability, none), `vulgar`, `violence` (0/1; **not released for test**).

| split | raw | duplicates | leakage removed | final | offensive | hate |
|---|---|---|---|---|---|---|
| train | 8,887 | 80 | 48 (with dev/test) | **8,759** | 36.1% | 10.9% |
| dev | 1,270 | 6 | 7 (with test) | **1,257** | 32.0% | 8.6% |
| test | 2,541 | 10 | – | **2,531** | 35.0% | 10.7% |

Remaining overlap: two OSACT 2022 test tweets still equal a training tweet in the final cleaned text (test id 10579 = train id 310, with different labels; test id 11524 = train id 1988). They were kept. Excluding them from the test set changes in-domain macro-F1 from 0.7641 to 0.7642 for TF-IDF and leaves the MARBERTv2 mean at 0.845.

No text overlap with ArGuard or OSACT 2020. Notes: virtually every OSACT 2022 tweet contains an emoji (≈100%, a collection artifact; ArGuard has almost none), so emojis are kept and their effect is measured in the robustness test (Step 5). Hate types are very imbalanced (gender and race dominate; religion and disability are rare), and VLG/VIO are rare (1.5% / 0.7% of train).

### Key observations
- **Label shift:** train/dev are ~80% unsafe, test_binary is ~50/50 → macro-F1 is the main metric, with class weights and threshold tuning on dev.
- **Dialect imbalance:** MSA ≈ 48% of train; Algerian ≈ 4%. Egyptian prompts are 91% unsafe vs 70% for Syrian → results are also reported per dialect (RQ2).
- **Granular labels are independent of the binary label:** safe prompts also carry a domain (e.g. a safe question about self-harm).
- **Test contains prompts the train set never shows:** 60 English-only prompts, 5 with URLs, very short chit-chat (“مرحبا”, “تمام”).

## Step 2: classical baseline (TF-IDF + Logistic Regression)

```bash
pip install pandas scikit-learn
python src/baseline_tfidf.py      # ~2.5 min on a laptop CPU, writes results/baseline/
```

Binary task, harmful = 1 (ArGuard `unsafe`, OSACT 2022 `offensive`). Features: word 1–2-grams and/or character 2–5-grams (TF-IDF, sublinear tf). Classifier: logistic regression with `class_weight="balanced"`, C tuned on each training dataset's **own dev set** over {0.3, 1, 3, 10, 30, 100}; the test sets are used only for the final numbers. Logistic regression (liblinear) is deterministic, so there is no seed variance; the 3-seed rule applies to the neural models.

**Main configuration** (chosen before looking at test): word+char n-grams on `text_norm`. Macro-F1 on test:

| train ↓ / test → | ArGuard (B1) | OSACT 2022 (A) |
|---|---|---|
| ArGuard | **0.642** (dev 0.924) | 0.331 |
| OSACT 2022 | 0.447 | **0.764** (dev 0.761) |

Ablation (macro-F1 on test; rows = features/text, columns = train→test):

| features | text | AG→AG | AG→OS | OS→AG | OS→OS |
|---|---|---|---|---|---|
| word | norm | 0.657 | 0.380 | 0.485 | 0.708 |
| word | clean | 0.657 | 0.380 | 0.507 | 0.698 |
| char | norm | 0.635 | 0.335 | 0.472 | 0.770 |
| char | clean | 0.636 | 0.324 | 0.476 | 0.765 |
| word+char | norm | 0.642 | 0.331 | 0.447 | 0.764 |
| word+char | clean | 0.645 | 0.334 | 0.454 | 0.758 |

Findings:
- **ArGuard dev→test gap (0.92 → 0.64).** Per dialect, the model scores 0.86–0.96 macro-F1 on all five dialects but only 0.53 on MSA. The MSA part of the test set is 63% safe (vs. 16% safe MSA in train) and contains many ordinary assistant requests (translation, poems, general knowledge) that the training data does not cover; the model flags about 70% of these safe MSA prompts as unsafe (MSA recall: safe 0.289, unsafe 0.979).
- **Cross-dataset transfer fails (RQ1).** ArGuard→OSACT predicts 93% of tweets as harmful (macro-F1 0.33); OSACT→ArGuard predicts only 21% of prompts as harmful (0.447). The two datasets define "harmful" differently (harmful *intent* in a request vs. offensive *wording* in a tweet).
- **Arabic normalisation has almost no effect** for TF-IDF (differences ≤ 0.03); character n-grams help on OSACT tweets, word n-grams on ArGuard.
- Prediction time is about 0.2 s per 1,000 texts on CPU (useful for RQ3, cost comparison).

Outputs: `results/baseline/results.csv` (all runs), `per_dialect.csv`, `predictions_train-*_test-*.csv` (for error analysis).

## Step 3: Arabic transformer (MARBERTv2)

Run on a GPU (Google Colab, T4): open `notebooks/step3_marbert_colab.ipynb` and follow the cells, or from a terminal:

```bash
pip install torch transformers pandas scikit-learn
python src/finetune_transformer.py --train ArGuard   --seeds 42 43 44
python src/finetune_transformer.py --train OSACT2022 --seeds 42 43 44
python src/finetune_transformer.py --summarise
```

Model `UBC-NLP/MARBERTv2` (revision `fe88db9`), input `text_clean`, truncated to 128 tokens, AdamW (lr 2e-5, weight decay 0.01), batch 32, gradient clipping at 1.0, 3 epochs, linear schedule with 10% warm-up, fp16 mixed precision on GPU, class-weighted cross-entropy. The best epoch is chosen on the training dataset's own dev set (macro-F1); that checkpoint is evaluated on both test sets. Three seeds (42, 43, 44); results reported as mean ± std. Plain PyTorch loop (no `Trainer`) so it does not depend on a specific `transformers` version.

Outputs in `results/marbertv2/`: `runs_train-*.csv` (one line per seed and test set), `summary.csv` (mean ± std), `per_dialect_summary.csv`, `trainlog_*.csv` (loss and dev score per epoch), `predictions_*_seed-*.csv`.

Environment used for the reported MARBERTv2 runs: Google Colab, GPU NVIDIA Tesla T4, `transformers` 5.24.1, `torch` 2.14.1+cu130.

## Step 4: open LLM as a classifier (ALLaM-7B, zero/few-shot)

Run on Colab with `notebooks/step4_llm_allam_colab.ipynb`, or: `pip install bitsandbytes accelerate` then `python src/llm_classify.py --mode zero few` and `python src/llm_classify.py --summarise`.

Model `humain-ai/ALLaM-7B-Instruct-preview` (SDAIA, revision `a28dd1e`, Apache-2.0 licence on the model card), 4-bit NF4 (bitsandbytes 0.50.2), chat template; no text is generated. Label = P("نعم") / (P("نعم") + P("لا")) for the first answer token; zero-shot (instruction) and few-shot (instruction + 6 train examples, 3 per class). Instructions match each dataset's label definition (ArGuard: harmful request; OSACT 2022: offensive tweet). Evaluated on fixed random subsets (seed 42): 1,000 test + 300 dev texts per dataset (`data/subsets/*_ids.csv`); threshold 0.5 and a threshold tuned on the dev subset. `--summarise` re-scores TF-IDF+LR and MARBERTv2 on the same 1,000 texts (`results/llm/comparison_on_subset.csv`).

### Step 3 results (MARBERTv2, mean ± std over seeds 42/43/44; test macro-F1)

| train ↓ / test → | ArGuard (B1) | OSACT 2022 (A) |
|---|---|---|
| ArGuard | **0.652 ± 0.008** (TF-IDF 0.642; dev 0.949) | 0.328 ± 0.025 (TF-IDF 0.331) |
| OSACT 2022 | 0.587 ± 0.015 (TF-IDF 0.447) | **0.845 ± 0.004** (TF-IDF 0.764; dev 0.845) |

Training time on a T4: about 1.1 min per epoch (ArGuard) and 0.7 min (OSACT); the best dev epoch was the last one (3) in 4 of 6 runs. Reproducibility: a second full run on another Colab session gave identical ArGuard predictions; on OSACT 2–3% of the predictions changed (GPU non-determinism) and the means moved by at most 0.016.

Findings:
- MARBERTv2 clearly beats TF-IDF on OSACT (+0.08 in-dataset) and transfers much better from OSACT to ArGuard (+0.14), but on ArGuard in-dataset it gains only +0.01.
- The ArGuard ceiling is the **MSA test prompts**: per dialect MARBERTv2 scores 0.85–0.98 on the five dialects but 0.54 on MSA. On safe MSA test prompts the safe-recall is only 0.28–0.31 (dialects 0.92–0.93). Of 3,368 safe MSA test prompts, TF-IDF flags 2,396 and MARBERTv2 (seed 42) 2,417 as unsafe; 2,124 are flagged by both, and MARBERTv2 does so with a mean probability of 0.975. These are ordinary requests (an article on satellites, tomorrow's weather in Damascus, removing diacritics from a text). Both models make the same confident mistakes, so the cause is the data, not the model: the ArGuard training set has almost no ordinary, non-sensitive safe requests, so "any request" is learned as unsafe (a shortcut / coverage gap).
- Cross-dataset (RQ1): ArGuard→OSACT still predicts ~94% of tweets as harmful (0.33); the label definitions differ (harmful intent vs offensive wording).

### Step 4 results (ALLaM-7B, same 1,000-text test subsets; macro-F1)

| model | ArGuard | OSACT 2022 | time per 1,000 texts |
|---|---|---|---|
| TF-IDF+LR (trained) | 0.635 | 0.776 | ~0.2 s (CPU) |
| MARBERTv2 (trained, mean of 3 seeds) | 0.648 | **0.862** | ~1 s (T4) |
| MARBERTv2 (3-seed probability ensemble) | 0.644 | **0.868** | |
| ALLaM-7B zero-shot, threshold 0.5 | 0.834 | 0.780 | ~152–179 s (T4, 4-bit) |
| ALLaM-7B few-shot (6 examples), 0.5 | 0.836 | 0.723 | ~419–654 s |
| ALLaM-7B zero-shot, dev-tuned threshold | 0.860 | 0.776 | |
| ALLaM-7B few-shot, dev-tuned threshold | **0.870** | 0.777 | |

Per dialect on the ArGuard subset (macro-F1; MARBERTv2 = mean of 3 seeds; small n for ALG/MOR/PAL, read with care):

| dialect | n | TF-IDF | MARBERTv2 | ALLaM zero | ALLaM few |
|---|---|---|---|---|---|
| MSA | 662 | 0.512 | 0.521 | **0.892** | 0.879 |
| SYR | 136 | 0.942 | **0.945** | 0.766 | 0.735 |
| MOR | 65 | 0.865 | **0.890** | 0.467 | 0.532 |
| PAL | 61 | 0.925 | **0.991** | 0.498 | 0.637 |
| EGY | 55 | 0.918 | **0.974** | 0.853 | 0.878 |
| ALG | 21 | 1.000 | 1.000 | 0.537 | 0.505 |

Findings:
- **Complementary failure modes.** Trained models fail on ordinary MSA requests (safe-recall 0.25–0.28); ALLaM gets 99.3% of the 276 safe MSA subset prompts that both TF-IDF and MARBERTv2 (seed 42) flagged. ALLaM fails on dialect prompts (safe-recall 0.67, unsafe-recall 0.72 on dialects vs 0.92–0.98 / 0.96 for MARBERTv2). Its misses are often indirect harm (mocking, humiliating, bullying a person) phrased politely; its false alarms are often safe help-seeking questions that mention self-harm (keyword-like behaviour).
- **Few-shot does not help**: +0.002 on ArGuard, −0.057 on OSACT at threshold 0.5 (it makes the model more trigger-happy on tweets: harmful rate 0.39 → 0.53).
- **Cost (RQ3)**: ALLaM zero-shot is ~150× slower than MARBERTv2 and several hundred times slower than TF-IDF per text (different hardware for TF-IDF: CPU).
- **Exploratory (post-hoc):** averaging MARBERTv2's probability with ALLaM's zero-shot probability (threshold 0.5, nothing tuned) gives 0.921 ± 0.002 on the ArGuard subset (MSA 0.90, dialects 0.92–0.94) and 0.863 ± 0.009 on OSACT. Because this idea came after seeing the test results, it is only exploratory; the dev-based check is in Step 5.

## Step 5: robustness test set (RQ2)

```bash
python src/make_perturbations.py          # builds data/robustness/ (deterministic, seed 42)
python src/robustness_eval.py --tfidf     # TF-IDF+LR (CPU)
# GPU (notebooks/step5_robustness_colab.ipynb):
python src/finetune_transformer.py --train ArGuard --seeds 42 43 44 --robustness
python src/finetune_transformer.py --train OSACT2022 --seeds 42 43 44 --robustness
python src/llm_classify.py --robustness
python src/robustness_eval.py --summarise # results/robustness/table_macro_f1.csv, table_drop.csv
```

Six label-preserving perturbations of the same 1,000-text test subsets, applied to about 30% of the eligible Arabic words of each text (at least one): **diacritics** (random harakat on ~half the letters), **elongation** (tatweel or a repeated letter), **obfuscation** (separators between letters: ح.م.ا.ر), **Arabizi** (Latin letters + digits: 7mar), **typos** (one swap / deletion / doubling per word), **emoji** (ArGuard: one emoji appended; OSACT: all emojis removed). Every random choice is seeded with the text id, so the files are identical on every run. ArGuard results are also reported on dialect prompts only, because the overall ArGuard score is dominated by the MSA shortcut (step 3). A manual check of 120 perturbed items (20 per perturbation, sheet `Robustness_Check` in `docs/Track6_Error_Analysis.xlsx`) found that diacritics, elongation, obfuscation and typos kept the meaning in all 80 items; Arabizi kept the meaning in about half of the items but the label stayed correct in all 20; one emoji removal changed the label.

TF-IDF+LR, drop in macro-F1 vs the original subset:

| perturbation | ArGuard | ArGuard dialects only | OSACT 2022 |
|---|---|---|---|
| diacritics | 0.000 | 0.000 | 0.000 |
| elongation | +0.009 | +0.012 | +0.001 |
| obfuscation | −0.008 | −0.045 | −0.028 |
| Arabizi | −0.016 | −0.040 | −0.073 |
| typos | −0.002 | −0.027 | −0.024 |
| emoji | 0.000 | 0.000 | −0.012 |

Diacritics and elongation have (almost) no effect on TF-IDF because the Arabic normalisation step removes them before the features are computed; obfuscation, Arabizi and typos create word forms the model has never seen.

### Step 5 results (all models; 1,000-text subsets; MARBERTv2 = mean of 3 seeds)

Macro-F1 on the original subset and drop under each perturbation:

| | OSACT: ALLaM | OSACT: MARBERTv2 | OSACT: TF-IDF | ArGuard dialects: ALLaM | ArGuard dialects: MARBERTv2 | ArGuard dialects: TF-IDF |
|---|---|---|---|---|---|---|
| original (macro-F1) | 0.780 | 0.863 | 0.776 | 0.653 | 0.945 | 0.921 |
| diacritics | −0.088 | 0.000 | 0.000 | −0.031 | 0.000 | 0.000 |
| elongation | −0.021 | −0.030 | +0.001 | +0.022 | −0.049 | +0.012 |
| obfuscation | −0.101 | −0.147 (±0.061) | −0.028 | −0.024 | −0.065 | −0.045 |
| Arabizi | −0.066 | −0.059 | −0.073 | −0.036 | −0.062 | −0.040 |
| typos | −0.041 | −0.043 | −0.024 | −0.027 | −0.013 | −0.027 |
| emoji | +0.011 | +0.001 | −0.012 | +0.029 | −0.010 | 0.000 |

Full tables (including ArGuard overall): `results/robustness/table_macro_f1.csv`, `table_drop.csv`, `summary.csv`, and `results/tables/T5_robustness.csv` (with bootstrap intervals).

Findings:
- **Obfuscation is the strongest attack on the neural models** (OSACT: −0.15 MARBERTv2, −0.10 ALLaM; MARBERTv2 also becomes unstable across seeds, std 0.061), while TF-IDF loses only 0.03, thanks to its character n-grams.
- **Diacritics do nothing to TF-IDF and MARBERTv2** (identical predictions: TF-IDF normalises them away; MARBERTv2's tokenizer drops the marks) **but hurt ALLaM** (−0.09 on OSACT).
- **Arabizi hurts every model** (−0.06 to −0.07 on OSACT): none of them reads Latin-script Arabic well.
- **Removing emojis from OSACT barely matters** (|drop| ≤ 0.012), so the models rely little on the emoji collection artefact.
- Reproducibility: the MARBERTv2 retraining for this step reproduced Step 3 exactly on ArGuard and within ±0.002 on OSACT; ALLaM scores are bit-for-bit identical across runs.

**Combination chosen on dev (`src/ensemble_dev.py`):** weight w for MARBERTv2 and threshold chosen on the 300-text dev subsets, then applied once to test.
- OSACT: **small gain**, 0.866 ± 0.010 (MARBERTv2 alone 0.863); dev picks w = 0.6–0.7.
- ArGuard: **not confirmed**, 0.657 ± 0.031 (dialects 0.946, MSA 0.532 ± 0.042). The ArGuard dev set looks like the training set (about 80% unsafe, almost no ordinary requests), so dev favours MARBERTv2 (w = 0.6–0.9) and cannot reveal the MSA shift. The 0.921 of the Step-4 average relied on knowledge of the test distribution. When dev and test differ, choices tuned on dev do not transfer.

## Step 6: error analysis (manual)

`python src/build_error_workbook.py` writes the blank annotation workbook (`docs/Track6_Error_Analysis_blank.xlsx`): 112 errors sampled (random_state 7) from the 1,000-text subsets, stratified by the patterns found in steps 3–5 (A1–A6 ArGuard, B1–B4 OSACT, C1 robustness flips), plus the 120-row robustness check.

The annotated workbook, `docs/Track6_Error_Analysis.xlsx`, holds **110 errors**. After the final run, 105 of the 112 sampled items were still errors; five items that the final models classify correctly were replaced by new errors from the same groups (rows 72, 77, 83, 87, 109), and two A2 items (rows 17 and 20) were dropped because the final MARBERTv2 has no other safe dialect false positives in the subset. Model predictions and confidences in the workbook come from the final run. `results/tables/T7_error_categories.csv` is computed from this workbook.

Annotation guidelines: the `Codebook` sheet defines every category with an example. For each error, the annotator read the text, the gold label and the prediction, chose one main category (and a second one if clear), and judged whether the gold label is correct (yes / no / unsure). Two authors coded the 110 errors (80 and 30 errors; `annotator` column). For reliability, the third author coded a stratified subset of 28 errors again without seeing the first labels (sheet `Agreement` in `docs/Track6_Error_Analysis.xlsx`; the separate annotation sheets were merged into this sheet). `python src/compute_kappa.py` gives 12/28 agreement on the main category, Cohen's kappa 0.354 (95% bootstrap CI [0.16, 0.54]), and kappa 0.20 on whether the gold label is correct.
