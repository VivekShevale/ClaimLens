# Claim filter: results

All numbers are on held-out test sets that were never used for training or model selection.

* **Debates:** ClaimBuster `groundtruth.csv`, 1,031 sentences labelled by experts.
* **Tweets:** CT22 1B dev_test + test, 1,158 COVID-19 tweets.

## Final comparison (3 seeds each, mean ± std) — `notebooks/04_combined_training.ipynb`

| Metric | Debates only (v3 recipe) | **Debates + 1B tweets (v4)** |
|---|---|---|
| Debates: check-worthy F1 | 0.877 ± 0.010 | **0.883 ± 0.023** |
| Debates: macro F1 (3 classes) | 0.824 ± 0.012 | 0.810 ± 0.021 |
| Debates: factual ROC-AUC | 0.984 | 0.980 |
| **Tweets: claim ROC-AUC** | 0.716 ± 0.014 | **0.800 ± 0.010** |
| **Tweets: claim average precision** (random = 0.62) | 0.790 ± 0.014 | **0.864 ± 0.009** |
| Tweets: share flagged (true share = 62%) | 82% | **58%** |

Per-seed results: [`combined_vs_debates_runs.csv`](combined_vs_debates_runs.csv).

**Takeaways**

* Adding CT22 1B tweets raised tweet ROC-AUC by 0.084, about six times the seed spread. Debate scores stayed
  within their own run-to-run noise.
* Tweet F1 isn't a useful measure here: 62% of test tweets contain a claim, so flagging everything already
  gives F1 0.767.
* Tweets remain much harder than debates (AUC 0.80 vs 0.98). There are few training tweets, all on one topic, and
  words like *covid* and *moderna* aren't in 2014-era GloVe.

## How we got here (single runs, so differences under about 0.03 are noise)

| Version | Change | Debates macro F1 | Debates check-worthy F1 | Notebook |
|---|---|---|---|---|
| v1 | BiLSTM, random embeddings | 0.827 | 0.876 | 01 |
| v2 | + GloVe 300d | 0.828 | 0.895 | 02 (first run) |
| v3 | + tokeniser splits contractions like GloVe | 0.797 – 0.842 | 0.890 | 02 |
| v4 | + CT22 1B claim tweets (partial-label loss) | 0.810 ± 0.021 | 0.883 ± 0.023 | 04 |

* GloVe gave a consistent gain on **validation** F1 (about 0.66 → 0.68 in every run).
* Changes after that are inside the noise on debates. The two v3 runs differ by 0.045 on almost identical
  data, which is why the final comparison uses 3 seeds.

## Data that was tested and rejected — `notebooks/03_out_of_domain_tweets.ipynb`

| Dataset | Result | Why it wasn't used for training |
|---|---|---|
| CheckThat! 2023/2024 English debates | — | It is the ClaimBuster data itself: same sentence IDs and text. It would leak the test set. |
| CT22 1A check-worthy tweets | ROC-AUC 0.47 (chance) | It measures *harm / public interest* among claims, not *is there a claim*. Every 1A tweet already contains a claim. |
| CT22 1B claim tweets | ROC-AUC 0.705 before training on it | **Used:** it matches the ClaimBuster idea of a factual claim. |

**Lesson:** extra data only helps when its labels mean the same thing as yours. Two of the three candidates would
have made the model worse while looking like "more data".

# Evidence check (NLI): results — `notebooks/05_nli_fever.ipynb`

Ready-made `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (pinned revision), FEVER gold-evidence splits.
Per-split numbers: [`nli_fever_eval.csv`](nli_fever_eval.csv).

| Model | Val accuracy | Val macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| Biggest class only | — | — | 0.403 | — |
| Claim only (TF-IDF + logistic regression) | 0.560 | 0.564 | 0.538 | 0.543 |
| **DeBERTa-v3-base NLI** | **0.833** | **0.837** | **0.819** | **0.823** |

Test breakdown: SUPPORTS F1 0.898, REFUTES 0.802, NOT ENOUGH INFO 0.769. The largest error is NOT ENOUGH INFO
predicted as REFUTES (1,617 of 6,456).

* **Evidence goes first.** With claim and evidence swapped, macro F1 drops to 0.528 (SUPPORTS recall 0.11).
* **Not a clean held-out score:** the model was trained on FEVER-NLI, built from the same FEVER claims.
* **Fine-tuning our own model was dropped:** training DeBERTa-v3-small ran out of system memory on this laptop.
