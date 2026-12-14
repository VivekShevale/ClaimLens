# ClaimLens

**An agentic fact-checker that finds the claims worth checking before it looks for evidence.**

ClaimLens reads a piece of text (a speech, an article, a social media post) and:

1. **Finds the claims** — a BiLSTM classifier, trained from scratch, scores every sentence as *non-factual*,
   *unimportant factual* or *check-worthy*. ✅ done
2. **Checks them against evidence** — searches Wikipedia and the web, keeps the most relevant sentences and lets a
   natural-language-inference model decide whether they *support* or *refute* the claim. ✅ done
3. **Reports a verdict with citations** — an agent loop that plans, searches and explains. 🔜 planned

## Claim filter: results

The final model (v4) was trained on US presidential debates (ClaimBuster) plus COVID-19 tweets (CLEF CheckThat! 2022).

| Test set | Metric | Score |
|---|---|---|
| Debates (expert labels, 1,031 sentences) | check-worthy F1 | **0.883 ± 0.023** |
| Debates | ranking: factual vs not (ROC-AUC) | 0.980 |
| Tweets (1,158 COVID-19 tweets) | ranking: claim vs not (ROC-AUC) | **0.800 ± 0.010** (0.716 without tweet training) |

Mean ± std over 3 training seeds. Full results, ablations and rejected datasets: [`reports/results.md`](reports/results.md).

Some findings along the way:

* **Run-to-run noise is larger than most "improvements".** Two runs on near-identical data differed by 0.045 macro F1,
  so the final comparison uses several seeds.
* **More data only helps if its labels mean the same thing.** CheckThat! 2023/24 debate data turned out to *be*
  ClaimBuster (it would leak the test set). CT22 1A tweets measure harm, not claims (the model scores at chance on it).
  Only CT22 1B helped.
* **Partial-label loss.** Tweets say only *claim / no claim*, so "claim" tweets push up
  P(unimportant) + P(check-worthy) together, without inventing a check-worthiness label.

## Evidence check (NLI): results

A ready-made model, [DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli),
scored on FEVER (claim + Wikipedia evidence → SUPPORTS / REFUTES / NOT ENOUGH INFO) in `notebooks/05_nli_fever.ipynb`.

| Model | FEVER test accuracy | macro F1 |
|---|---|---|
| Claim only (TF-IDF, never sees the evidence) | 0.538 | 0.543 |
| **DeBERTa-v3-base NLI** | **0.819** | **0.823** |

The model was trained on FEVER-NLI, so it may know some test claims: this shows it works here, not a clean held-out
score. Its main mistake is calling unrelated evidence a contradiction (NOT ENOUGH INFO → REFUTES).

## Project structure

```
ClaimLens/
├── app/                        the application package (import as app.…)
│   ├── ml/                     ✅ BiLSTM + ClaimClassifier (own model), PairClassifier (NLI and reranker loader)
│   ├── schemas/                pydantic schemas: tool arguments and results
│   ├── services/               business logic
│   │   ├── claim_service.py    ✅ split text into sentences, score them with the BiLSTM, rank them
│   │   ├── wikipedia_service.py  ✅ Wikipedia search and page text (MediaWiki API)
│   │   ├── web_search_service.py ✅ web search through Tavily
│   │   ├── rerank_service.py   ✅ cross-encoder: most relevant sentences for a claim
│   │   ├── nli_service.py      ✅ NLI: does a sentence support or refute the claim?
│   │   └── evidence_service.py ✅ search → sentences → rerank → NLI → verdict with citations
│   ├── tools/                  LangChain tools bound to the agent; they call the services
│   │   ├── claim_tools.py      ✅ find_claims tool
│   │   └── evidence_tools.py   ✅ check_claim tool
│   ├── agent/                  🔜 LangGraph-style state, nodes and graph
│   ├── api/                    🔜 CLI and web demo entry points
│   ├── utils/                  log_utils.py (logging), text_utils.py (mojibake, quotes, tweets)
│   ├── config.py               settings from .env
│   ├── constants.py            every fixed value: URLs, checksums, regexes, sizes
│   ├── enums.py                labels, splits, CT22 subtasks
│   ├── exceptions.py           named application errors
│   └── paths.py                every file location in one place
├── scripts/                    rebuild the data from scratch
│   ├── download_data.py        downloads every dataset, then runs the scripts below
│   ├── prepare_claimbuster.py
│   ├── prepare_ct22.py
│   ├── prepare_fever.py
│   ├── build_glove_subset.py
│   └── download_models.py      ready-made NLI and reranker models, pinned revisions
├── notebooks/                  model experiments, in order
│   ├── 01_bilstm_training.ipynb        v1: BiLSTM from scratch
│   ├── 02_bilstm_glove.ipynb           v2/v3: GloVe embeddings, GloVe-style tokeniser
│   ├── 03_out_of_domain_tweets.ipynb   does a debate model work on tweets?
│   ├── 04_combined_training.ipynb      v4: debates + tweets, 3 seeds each
│   └── 05_nli_fever.ipynb              NLI model scored on FEVER
├── tests/                      pytest
├── reports/                    results tables and per-seed CSV
├── data/                       not committed: see data/README.md
├── models/                     not committed: see "Trained model" below
└── requirements.txt            pinned dependencies
```

## Quick start

```bash
# 1. Environment (Python 3.11)
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130   # or the CPU build
pip install -r requirements.txt
copy .env.example .env            # Linux/macOS: cp .env.example .env
# then set WIKIPEDIA_CONTACT (your repo URL or email: Wikipedia requires it)
# and optionally TAVILY_API_KEY (free at tavily.com; without it web search runs keyless with a low limit)

# 2. Data (ClaimBuster + CT22 tweets + FEVER + GloVe subset) and the NLI + reranker models (460 MB)
python -m scripts.download_data --glove
python -m scripts.download_models

# 3. Tests
python -m pytest

# 4. Train: run notebooks/04_combined_training.ipynb (about 25 min on an RTX 4050 laptop GPU)
#    or download the trained model from the GitHub release into models/
```

Find the claims in a piece of text:

```python
from app.tools.claim_tools import find_claims

find_claims.invoke({"text": "Thank you all for coming. Unemployment has doubled since 2019 and the deficit hit 3 trillion dollars."})
# [{'sentence': 'Unemployment has doubled since 2019 and ...', 'p_check_worthy': 0.999, 'p_factual': 1.0}]
```

Check a claim against Wikipedia and web evidence:

```python
from app.tools.evidence_tools import check_claim

check_claim.invoke({"claim": "The Eiffel Tower is in Berlin."})
# {'claim': ..., 'verdict': 'refuted', 'evidence': [{'text': ..., 'url': ..., 'stance': 'REFUTES', 'p_refutes': ...}]}
```

## Trained model

Models are not committed. The final v4 model is attached to the GitHub release; put both files in `models/`:

| File | Contents |
|---|---|
| `bilstm_combined_classifier.pt` | weights, training config and label names |
| `vocab_combined.json` | word list (index = embedding row) |

The NLI model is not ours: `python -m scripts.download_models` puts
[MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli)
(MIT) in `models/nli_deberta_base/`.

Notebooks 01 and 02 also write the older v1 and v3 models there. v1 uses an older tokeniser, so `ClaimClassifier`
can't load it.

## Data and credits

* **ClaimBuster:** F. Arslan, N. Hassan, C. Li, M. Tremayne (2020). *ClaimBuster: A Benchmark Dataset of Check-worthy
  Factual Claims.* Zenodo. https://doi.org/10.5281/zenodo.3609356 (CC BY 4.0)
* **CLEF CheckThat! 2022 Task 1:** Nakov et al. (2022), *Overview of the CLEF-2022 CheckThat! Lab Task 1 on Identifying
  Relevant Claims in Tweets.* Data: https://gitlab.com/checkthat_lab/clef2022-checkthat-lab
* **FEVER:** J. Thorne, A. Vlachos, C. Christodoulopoulos, A. Mittal (2018). *FEVER: a Large-scale Dataset for Fact
  Extraction and VERification.* NAACL. Gold-evidence version: copenlu/fever_gold_evidence (CC BY-SA 3.0)
* **NLI model:** M. Laurer et al. (2022), DeBERTa-v3-base-mnli-fever-anli, trained on MNLI, FEVER-NLI and ANLI (MIT)
* **GloVe:** J. Pennington, R. Socher, C. Manning (2014). *GloVe: Global Vectors for Word Representation.* EMNLP.

Details and licences: [`data/README.md`](data/README.md).
