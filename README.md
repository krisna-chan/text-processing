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
  (random swap / insertion / deletion), then Word2Vec / FastText embedding
  training.

## Project structure

```
tweet-sentiment-project/
├── scripts/
│   ├── preprocess.py          # preprocessing pipeline (v2)
│   ├── augment.py             # augmentation pipeline (v2, hardened)
│   └── embeddings.py          # Word2Vec / FastText training (v2)
├── data/
│   ├── raw/                   # annotated tweets exported from Doccano
│   ├── shared/                # shared 50-tweet set for peer re-annotation
│   ├── processed/             # outputs of preprocess.py (+ v1 snapshots)
│   ├── augmented/             # outputs of augment.py (originals + variants)
│   └── embeddings/            # models + doc-vector matrices from embeddings.py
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

# Embeddings: reads data/augmented/tweets_augmented.csv, writes data/embeddings/
./.venv/bin/python scripts/embeddings.py            # both models
./.venv/bin/python scripts/embeddings.py --model word2vec | fasttext
```

Deterministic: all three scripts use a fixed random seed (42); `embeddings.py`
additionally pins gensim's vector-initialization hash (`hashfxn`, SHA-256), so
reruns reproduce byte-identical vectors.

## Key decisions (full detail in `docs/PROCESS_REPORT.md`)

| Decision | Choice | Why |
|---|---|---|
| Stemming vs lemmatization | Lemmatization | Meaning-preserving, stable for downstream ML |
| Negation words | Kept (not stopped) | `not` is the strongest sentiment signal |
| Proper nouns | Protected | Product/game names must match entity metadata |
| Synonym hygiene | Filtered WordNet | TextAttack's raw synonyms produced profanity |
| Augmentation hardening | Retry + negation-safe ops | 58 no-op rows → 1; negation loss 3 → 0 |
| Originals in embedding corpus | Kept as `technique=original` rows | Embeddings previously trained only on perturbed duplicates |
| Duplicate variant removal | `drop_duplicates` per tweet | 17 no-op duplicate variants removed (588 → 571 + 98 originals) |
| Embedding algorithm | Skip-gram (`sg=1`) | Rare-word quality beats CBOW default on a ~900-word vocab |
| Doc vectors | `get_mean_vector` + L2 norm | FastText char n-grams cover OOV words; normalized means train better classifiers |

## Outputs

- `data/processed/tweets_preprocessed.csv` — 100 rows, avg tokens 20.2 → 11.5
- `data/processed/preprocessing_stages.csv` — per-stage output for every tweet
- `data/augmented/tweets_augmented.csv` — 669 rows: 98 originals + 571
  deduplicated swap/insert/delete variants (2 per technique per tweet)
- `data/embeddings/{word2vec,fasttext}.model` — trained gensim models
- `data/embeddings/tweets_{word2vec,fasttext}.npy` — 669×100 doc-vector matrices,
  row-aligned with `tweets_rows.csv` (`source_id, entity, label, technique,
  augmented_text`)
- `*_v1.csv` snapshots — pre-fix versions used for before/after comparison

> **Note for modeling:** the 669 rows contain up to 7 near-duplicates per source
> tweet. Any classifier evaluation must split **grouped by `source_id`** so
> variants never straddle the train/test boundary.