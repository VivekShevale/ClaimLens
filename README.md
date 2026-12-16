# ClaimLens

**A fact-checker that finds the claims worth checking before it looks for evidence.**

ClaimLens reads a piece of text (a speech, an article, a social media post) and:

1. **Finds the claims** — a BiLSTM classifier, trained from scratch, scores every sentence as *non-factual*,
   *unimportant factual* or *check-worthy*. It keeps the factual sentences and ranks them by check-worthiness:
   check-worthiness was learned from political debates and scores general facts (history, science) low. ✅ done
2. **Checks them against evidence** — searches Wikipedia and the web, keeps the most relevant sentences and lets a
   natural-language-inference model decide whether they *support* or *refute* the claim. ✅ done
3. **Reports a verdict with citations** — a fixed LangGraph pipeline runs every step in order. Gemini only
   rewrites the claims so each stands on its own (splits compound sentences, resolves "he" or "she"); the report is
   built from the verdicts and quotes the evidence behind each one, so nothing in it is written by the LLM. ✅ done

```
find_claims → rewrite_claims → search_evidence → rerank_evidence → check_claims → write_report
     └──────────── no claims ───────────────────────────────────────────────────────┘
```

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
│   │   ├── evidence_service.py ✅ per claim: gather sentences, rerank them, weigh them with NLI → verdict
│   │   ├── llm_service.py      ✅ Gemini chat model with structured output
│   │   └── report_service.py   ✅ Markdown report from the verdicts, quoting the evidence
│   ├── pipeline/
│   │   └── fact_check_pipeline.py ✅ LangGraph pipeline: one node per step, text in, report out
│   ├── prompts/                claim_prompt.py: the claim rewriting prompt
│   ├── utils/                  log_utils.py (logging), text_utils.py (cleaning), run_tracker.py (time, tokens)
│   ├── main.py                 ✅ web app: the page, the API, error handlers, model warm-up at startup
│   ├── routes/                 API endpoints: fact checks, health, the page
│   ├── helpers/                request handling: runs the pipeline off the event loop, shapes responses
│   ├── templates/index.html    ✅ the fact-check web page
│   ├── cli.py                  ✅ command line: python -m app.cli "text"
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
# and GOOGLE_API_KEY (Gemini, free at aistudio.google.com) to rewrite claims (optional: without it the
# sentences are checked as written),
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
from app.services.claim_service import ClaimService

ClaimService.find_claims("Thank you all for coming. Unemployment has doubled since 2019.", min_factual=0.3, top_k=5)
# [Claim(sentence='Unemployment has doubled since 2019.', p_check_worthy=0.999, p_factual=1.0)]
```

Check one claim against Wikipedia and web evidence:

```python
from app.services.evidence_service import EvidenceService

evidence = EvidenceService.rank_evidence(EvidenceService.gather_evidence("The Eiffel Tower is in Berlin."), top_k=5)
EvidenceService.weigh_evidence(evidence)
# ClaimCheckResult(claim=..., verdict=<Verdict.REFUTED: 'refuted'>, evidence=[EvidencePassage(...), ...])
```

Fact-check in the browser: start the web app, then open http://127.0.0.1:8000

```bash
uvicorn app.main:app --reload --reload-dir app
```

The models load at startup (a few seconds), so the first check doesn't wait for them. The page calls
`POST /api/v1/fact-checks` with `{"text": "..."}`; `GET /api/v1/health` reports whether the models are installed and
which keys are set; the API docs are at `/docs` (set `API_DOCS_ENABLED=false` in production).

Fact-check a whole text from the command line:

```bash
python -m app.cli "The Eiffel Tower, finished in 1889, is in Berlin and is 330 metres tall."
python -m app.cli --file speech.txt
```

The report goes to stdout; the run's time per step, Gemini tokens and search usage (Wikipedia requests, Tavily
credits) go to stderr and to the log
(`action=pipeline.run ... steps_ms=... total_tokens=...`):

```
Time: 14.3 s (find_claims 2.0 s, rewrite_claims 1.3 s, search_evidence 4.8 s, rerank_evidence 4.4 s, ...)
Tokens: 1 LLM call(s) in 1.1 s, 277 in, 52 out (0 reasoning), 329 total
Search: wikipedia 3 search(es), 12 request(s), 0 credit(s), 10.4 s; web 3 search(es), 3 request(s), 3 credit(s), 5.2 s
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
