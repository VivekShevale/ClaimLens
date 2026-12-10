# ClaimLens

**An agentic fact-checker that finds the claims worth checking before it looks for evidence.**

ClaimLens reads a piece of text (a speech, an article, a social media post) and:

1. **Finds the claims** — a BiLSTM classifier, trained from scratch, scores every sentence as *non-factual*,
   *unimportant factual* or *check-worthy*. ✅ done
2. **Checks them against evidence** — retrieval plus a natural-language-inference model. 🔜 next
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

## Project structure

```
ClaimLens/
├── app/                        the application package (import as app.…)
│   ├── ml/                     ✅ own model: BiLSTM, GloVe-style tokeniser, ClaimClassifier loader
│   ├── schemas/                pydantic input schemas (tool arguments)
│   ├── services/               business logic
│   │   └── claim_service.py    ✅ split text into sentences, score them with the BiLSTM, rank them
│   ├── tools/                  LangChain tools bound to the agent; they call the services
│   │   └── claim_tools.py      ✅ find_claims tool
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
│   └── build_glove_subset.py
├── notebooks/                  model experiments, in order
│   ├── 01_bilstm_training.ipynb        v1: BiLSTM from scratch
│   ├── 02_bilstm_glove.ipynb           v2/v3: GloVe embeddings, GloVe-style tokeniser
│   ├── 03_out_of_domain_tweets.ipynb   does a debate model work on tweets?
│   └── 04_combined_training.ipynb      v4: debates + tweets, 3 seeds each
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

# 2. Data (ClaimBuster + CT22 tweets + GloVe subset)
python -m scripts.download_data --glove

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

## Trained model

Models are not committed. The final v4 model is attached to the GitHub release; put both files in `models/`:

| File | Contents |
|---|---|
| `bilstm_combined_classifier.pt` | weights, training config and label names |
| `vocab_combined.json` | word list (index = embedding row) |

Notebooks 01 and 02 also write the older v1 and v3 models there. v1 uses an older tokeniser, so `ClaimClassifier`
can't load it.

## Data and credits

* **ClaimBuster:** F. Arslan, N. Hassan, C. Li, M. Tremayne (2020). *ClaimBuster: A Benchmark Dataset of Check-worthy
  Factual Claims.* Zenodo. https://doi.org/10.5281/zenodo.3609356 (CC BY 4.0)
* **CLEF CheckThat! 2022 Task 1:** Nakov et al. (2022), *Overview of the CLEF-2022 CheckThat! Lab Task 1 on Identifying
  Relevant Claims in Tweets.* Data: https://gitlab.com/checkthat_lab/clef2022-checkthat-lab
* **GloVe:** J. Pennington, R. Socher, C. Manning (2014). *GloVe: Global Vectors for Word Representation.* EMNLP.

Details and licences: [`data/README.md`](data/README.md).
