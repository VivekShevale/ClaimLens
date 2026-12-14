# Data

Nothing in this folder is committed. Rebuild it from the project root:

```bash
python -m scripts.download_data            # ClaimBuster + CT22 tweets + FEVER (~115 MB), then prepares them
python -m scripts.download_data --glove    # also GloVe (862 MB download, ~28 MB kept)
```

## Layout

```
data/
├── raw/                                  downloaded files, never edited
│   ├── claimbuster/                      crowdsourced.csv, groundtruth.csv, all_sentences.csv
│   ├── ct22_english/
│   │   ├── claim/                        CT22 Task 1B zips (verifiable factual claim, yes/no)
│   │   └── checkworthy/                  CT22 Task 1A zips (harm-based check-worthiness, yes/no)
│   └── fever/                            train.jsonl, valid.jsonl, test.jsonl (claim + evidence sentences)
└── processed/                            built by scripts/, read by notebooks/
    ├── claimbuster.csv                   23,416 debate sentences: train 20,146 / val 2,239 / test 1,031
    ├── ct22_claim.csv                    4,787 tweets: train 3,629 / test 1,158
    ├── ct22_checkworthy.csv              3,037 tweets: train 2,316 / test 721 (evaluation only)
    ├── glove_6B_300d_50k.npz             50k most common GloVe words + all training words, float16
    └── fever_nli.csv                     260,242 claim/evidence pairs: train 228,268 / val 15,935 / test 16,039
```

## Sources and licences

| Dataset | Source | Licence | Used for |
|---|---|---|---|
| ClaimBuster | Arslan, Hassan, Li & Tremayne (2020), [Zenodo 3609356](https://doi.org/10.5281/zenodo.3609356), version 1 | CC BY 4.0 | training, validation and test (debates) |
| CLEF CheckThat! 2022 Task 1 (English) | [gitlab.com/checkthat_lab/clef2022-checkthat-lab](https://gitlab.com/checkthat_lab/clef2022-checkthat-lab) | none stated: research use, don't redistribute | 1B: training + test (tweets); 1A: test only |
| FEVER (gold evidence version) | Thorne et al. (2018); evidence pairing by Atanasova et al. (2020), [copenlu/fever_gold_evidence](https://huggingface.co/datasets/copenlu/fever_gold_evidence) | CC BY-SA 3.0 | NLI model: training, validation and test |
| GloVe 6B | Pennington, Socher & Manning (2014), Stanford NLP | PDDL | initial word embeddings |

## Cleaning, in short

* **Mojibake repair:** 49 ClaimBuster sentences had text saved in one encoding and read in another
  (`itâ€™s` → `it's`). See `app/utils/text_utils.py`.
* **Duplicates:** repeated sentences are kept once; sentences with conflicting labels are dropped.
* **No leakage:** sentences that also appear in the test set are removed from training.
* **Tweets:** links, @mentions, `#` and HTML entities are removed.
* **Not used:** CheckThat! 2023/2024 English debate data is the ClaimBuster data itself, so it would leak the test set.
* **FEVER:** evidence text comes in Penn Treebank form (`-LRB-`, `it 's`) and is turned back into plain text,
  each sentence prefixed with its Wikipedia page title. Claims that also appear in val or test are removed from train.
