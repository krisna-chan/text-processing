# Tweet Sentiment Corpus — Preprocessing & Augmentation

NLP assignment pipeline: clean, preprocess, and augment a Twitter entity-sentiment
corpus annotated in Doccano.

## Overview

- **Corpus:** 100 tweets (balanced across Positive / Negative / Neutral /
  Irrelevant) sampled from the
  [twitter-entity-sentiment-analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
  dataset, fully annotated in Doccano.
- **Task:** entity-level sentiment — judge a tweet's sentiment toward the entity
  it mentions (entity stored per row).
- **Pipeline:** preprocessing (cleaning → contraction expansion → tokenization →
  stopword removal → lemmatization) followed by EDA-style text augmentation
  (random swap / insertion / deletion).

## Project structure

```
tweet-sentiment-project/
├── scripts/
│   ├── preprocess.py          # preprocessing pipeline (v2)
│   └── augment.py             # augmentation pipeline (v2, hardened)
├── data/
│   ├── raw/                   # annotated tweets exported from Doccano
│   ├── shared/                # shared 50-tweet set for peer re-annotation
│   ├── processed/             # outputs of preprocess.py (+ v1 snapshots)
│   └── augmented/             # outputs of augment.py (+ v1 snapshot)
├── docs/
│   ├── PROCESS_REPORT.md      # full process + decisions + rationale
│   └── ANNOTATION_INSTRUCTIONS.md  # guide for peer annotators
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

Download the NLTK data the scripts need:

```bash
./.venv/bin/python -c "import nltk; [nltk.download(p) for p in
['punkt_tab','stopwords','wordnet','omw-1.4','averaged_perceptron_tagger_eng']]"
```

## Usage

```bash
# Preprocess: reads data/raw/annotated_tweets.csv, writes data/processed/
./.venv/bin/python scripts/preprocess.py

# Augment: reads data/processed/tweets_preprocessed.csv, writes data/augmented/
./.venv/bin/python scripts/augment.py
```

Deterministic: both scripts use a fixed random seed (42), so reruns reproduce the
same output files.

## Key decisions (full detail in `docs/PROCESS_REPORT.md`)

| Decision | Choice | Why |
|---|---|---|
| Stemming vs lemmatization | Lemmatization | Meaning-preserving, stable for downstream ML |
| Negation words | Kept (not stopped) | `not` is the strongest sentiment signal |
| Proper nouns | Protected | Product/game names must match entity metadata |
| Synonym hygiene | Filtered WordNet | TextAttack's raw synonyms produced profanity |
| Augmentation hardening | Retry + negation-safe ops | 58 no-op rows → 1; negation loss 3 → 0 |

## Outputs

- `data/processed/tweets_preprocessed.csv` — 100 rows, avg tokens 20.2 → 11.5
- `data/processed/preprocessing_stages.csv` — per-stage output for every tweet
- `data/augmented/tweets_augmented.csv` — 588 augmented rows
  (98 tweets × swap/insert/delete × 2 variants)
- `*_v1.csv` snapshots — pre-fix versions used for before/after comparison