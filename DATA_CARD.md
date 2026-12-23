# Data Card — IS 0661 Track 6

Two public Arabic benchmarks are used. No new data was collected or annotated, apart from a manual error analysis of 110 model errors (with a double-coded subset of 28 for agreement).

## 1. Sources

| | ArGuard 2026, Track B, Subtask B1 | OSACT 2022 (OSACT5), Subtask A |
|---|---|---|
| Content | Arabic prompts written to an LLM | Arabic tweets |
| Labels used | `safe` / `unsafe` | `offensive` / `not_offensive` |
| Other labels kept | dialect, 7 harm domains (B2) | hate speech, hate type, vulgar, violence |
| Source | https://github.com/araieval/ArGuard-2026-tasks (`taskB/data`) | https://sites.google.com/view/arabichate2022 |
| Citation | Alam et al. (2026), ArabicNLP 2026 Shared Tasks | Mubarak et al. (2022), OSACT 2022 |
| Origin | Combines the Arabic-DialectSafety and AraSafe resources (task overview paper) | Arabic Twitter, collected by the task organisers |

## 2. Licence and terms of use

| Dataset | What the source says | Status |
|---|---|---|
| ArGuard 2026 | The repository README says dataset material is intended for research use under the task terms. The `taskB` and `taskB/data` READMEs say a dataset licence will be released with the data, but no licence file had been published in `taskB/data/` when checked (December 2026). | No explicit licence published; treated as research use under the task terms, with no public redistribution. |
| OSACT 2022 | The task page states that the data is public for research purposes only (non-commercial use). | Research / non-commercial use only. |

Consequences for this project:

- Data is used only for non-commercial academic research.
- Raw and cleaned text is **not** published in any public repository, apart from the four short examples quoted in the paper. It is shared only inside the course submission to the instructor.
- The public repository holds the code, the id lists in `data/subsets/` and the results. It leaves out the files with dataset text (`data/raw/`, `data/clean/`, `data/robustness/`, `docs/Track6_Error_Analysis.xlsx`) and the text column of the prediction files; `data/robustness/ArGuard_original.csv` is kept with ids, labels and dialects only.

## 3. Size and label distribution (after cleaning)

| Split | ArGuard | % unsafe | OSACT 2022 | % offensive |
|---|---|---|---|---|
| Train | 16,730 | 79.7% | 8,759 | 36.1% |
| Dev | 2,400 | 80.2% | 1,257 | 32.0% |
| Test | 7,798 | 49.4% | 2,531 | 35.0% |

ArGuard test set per dialect (safe / unsafe):

| Dialect | Safe | Unsafe | Total |
|---|---|---|---|
| MSA | 3,368 | 1,952 | 5,320 |
| Syrian | 291 | 739 | 1,030 |
| Moroccan | 123 | 346 | 469 |
| Egyptian | 38 | 400 | 438 |
| Palestinian | 88 | 260 | 348 |
| Algerian | 40 | 153 | 193 |

Important shift: safe prompts are 15.9% of ArGuard training MSA prompts but 63.3% of test MSA prompts.

OSACT 2022 hate-speech rate: 10.9% (train), 8.6% (dev), 10.7% (test). Hate types are dominated by gender and race/ethnicity/nationality.

## 4. What was removed or changed

| Step | ArGuard train / dev / test | OSACT train / dev / test |
|---|---|---|
| Raw rows | 16,835 / 2,405 / 7,809 | 8,887 / 1,270 / 2,541 |
| Empty text removed | 4 / 0 / 0 | 0 / 0 / 0 |
| Duplicates within split removed | 56 / 2 / 11 | 80 / 6 / 10 |
| Leakage removed (overlap with dev or test) | 45 / 3 / – | 48 / 7 / – |
| Final rows | 16,730 / 2,400 / 7,798 | 8,759 / 1,257 / 2,531 |

Official test sets are never changed except for exact in-split duplicates. Leakage is removed from train and dev only.

Remaining overlap: two OSACT 2022 test tweets still equal a training tweet in the final cleaned text (test id 10579 = train id 310, with different labels; test id 11524 = train id 1988). They were kept. Excluding them from the test set changes in-domain macro-F1 from 0.7641 to 0.7642 for TF-IDF and leaves the MARBERTv2 mean at 0.845. No train/dev/test overlap remains in ArGuard.

## 5. Privacy (PDPL)

In the cleaned text:

- URLs are replaced with `URL`.
- User handles are replaced with `USER`.
- Phone-like digit sequences (9 or more digits) are replaced with `PHONE`.
- Invisible characters are removed.

The source files in `data/raw/` are not modified. Masking does not give redistribution rights; see Section 2.

## 6. Known limitations

- The two datasets define harm differently: harmful intent in a prompt (ArGuard) vs offensive wording in a tweet (OSACT).
- ArGuard dialect and class balance are confounded: MSA test prompts are mostly safe, dialect prompts mostly unsafe.
- Few naturally code-switched items: 103 in the ArGuard test set and 51 in OSACT contain both Arabic and Latin letters.
- Almost every OSACT 2022 tweet contains an emoji; ArGuard prompts almost never do.
- The texts contain offensive, sexual and violent content.
