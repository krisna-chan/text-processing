# Twitter Sentiment — Annotation, Augmentation, Preprocessing & Embeddings

Text mining coursework: annotate a tweet corpus in Doccano, score inter-annotator
agreement, augment the data, preprocess it, vectorise it, and train word
embeddings on it.

**Group 2** — augmentation uses random swapping, random insertion, and random
deletion via the TextAttack framework.

This repository combines two iterations of the same assignment: the **group
pipeline** (`scripts/`, canonical) and a later **hardened v2 pipeline**
(`scripts/text_processing/`, kept for reference with its own data tree and
process docs).

## Pipeline

```
annotate (Doccano)  ->  score agreement  ->  AUGMENT  ->  preprocess  ->  vectorise / embed
```

Augmentation runs **before** preprocessing, as the brief specifies. That order
matters: the augmenters see natural English, so WordNet synonym insertion has
real words to work with. Run it after lemmatization and `was` is already `be`,
which degrades the synonym lookups.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/doccano_export.py` | Pull annotations out of Doccano via its REST API |
| `scripts/score.py` | **Scoring** — Cohen's + Fleiss' kappa for N annotators |
| `scripts/validate.py` | Validate an export, compare two annotators |
| `scripts/augment.py` | **Data augmentation** — TextAttack swap / insert / delete |
| `scripts/preprocess.py` | 14-stage cleaning pipeline (`--csv`, `--tag`) |
| `scripts/vectorize.py` | Bag-of-Words count matrices, uni/bi/tri-grams |
| `scripts/embeddings.py` | **Word2Vec (CBOW + skip-gram) & FastText** training + comparison |
| `scripts/doccano_setup.py` | Build a reproducible Doccano project from a CSV |

### Hardened v2 pipeline (`scripts/text_processing/`)

An independent second iteration with extra guards: negation-safe augmentation
retries, no-op duplicate removal, SHA-256-pinned gensim hashing for
byte-reproducible vectors, and skip-gram + L2-normalised mean-pool document
vectors. Full rationale in `docs/PROCESS_REPORT.md`; peer-annotation guide in
`docs/ANNOTATION_INSTRUCTIONS.md`. Its data lives under `data/text_processing/`.

```bash
./.venv/bin/python scripts/text_processing/preprocess.py    # raw -> processed
./.venv/bin/python scripts/text_processing/augment.py       # processed -> augmented
./.venv/bin/python scripts/text_processing/embeddings.py    # augmented -> models + .npy doc vectors
```

> Modeling note (v2): its 669 rows contain up to 7 near-duplicates per source
> tweet — split train/test **grouped by `source_id`** so variants never straddle
> the boundary.

## Setup

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
```

```bash
./.venv/bin/python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','stopwords','wordnet','omw-1.4','averaged_perceptron_tagger_eng']]"
```

## Usage

```bash
./.venv/bin/python scripts/augment.py
```

```bash
./.venv/bin/python scripts/preprocess.py --csv data/augmented_corpus.csv --tag augmented
```

```bash
./.venv/bin/python scripts/vectorize.py --csv data/processed/tweets_preprocessed_augmented.csv --tag augmented
```

```bash
./.venv/bin/python scripts/embeddings.py --csv data/processed/tweets_preprocessed_augmented.csv --tag augmented
```

```bash
./.venv/bin/python scripts/score.py exports/*.csv
```

## Augmentation

| Technique | TextAttack class |
|---|---|
| Random swapping | `WordInnerSwapRandom` |
| Random insertion | `WordInsertionRandomSynonym` |
| Random deletion | `WordDeletion` |

Seed 42, so reruns reproduce the output exactly. 100 tweets → 698 rows
(2 variants per technique per tweet, plus the originals).

Two guards run on every generated variant:

**Negation preservation.** Random deletion can delete `not`, which silently
flips a Negative tweet to Positive and poisons the training data. Variants that
drop a negation present in the source are rejected and retried. Verified: 0 lost.

**Synonym hygiene.** WordNet synsets contain vulgar lemmas, so random synonym
insertion drops profanity into unrelated tweets — the first run inserted
`penis` into a tweet about a community event. Variants introducing a blocked
word not already in the source are rejected. Verified: 0 introduced.

Label balance is preserved to within 0.4 percentage points across all classes.

## Scoring

`scripts/score.py` takes any number of Doccano exports and reports:

- pairwise **Cohen's kappa** (scikit-learn) for every pair
- **Fleiss' kappa** (statsmodels) across all annotators at once
- exact-match agreement and per-label kappa, for the multi-label rows
- the most contested tweets, with each annotator's vote

It refuses to score until it has proven every file covers the same documents
with identical text — misaligned files would produce a meaningless number.

Cohen's kappa is agreement after subtracting the agreement two people would
reach by guessing with the same label frequencies, which is why it always sits
below the raw percentage. Landis & Koch (1977) bands: `<0.20` slight,
`0.21–0.40` fair, `0.41–0.60` moderate, `0.61–0.80` substantial, `>0.80` almost
perfect.

## Annotation scheme

Four labels: `Positive`, `Negative`, `Neutral`, `Irrelevant`, judged **towards
the entity** named in each row.

Two labels may be combined where a tweet genuinely sits in both places
(`Irrelevant+Positive`, `Neutral+Positive`). `Positive+Negative` is forbidden —
a tweet cannot be both favourable and hostile towards the same entity.
`scripts/validate.py` enforces this on every export.

See `SHARED_SETUP.md` for the full protocol used to keep multiple annotators'
projects identical.

## Preprocessing

14 stages: entity-tag stripping, HTML unescaping, URL/mention removal, hashtag
unwrapping, lowercasing, **contraction expansion**, elongation squashing,
punctuation/digit removal, whitespace normalisation, **word tokenization**
(NLTK `TweetTokenizer`), **stopword removal**, **lemmatization** (WordNet with
POS tags), and short-token removal.

**Lemmatization over stemming** — Porter turns `terrible` into `terribl` and
`really` into `realli`, destroying the words that carry the sentiment.

**Negations are kept, not stopped** — NLTK's stopword list contains `not`, `no`,
`never`. Removing them turns *"not good"* into *"good"*, inverting the polarity
of exactly the tweets labelled Negative. 31 words are restored, leaving 172
active stopwords.

## Embeddings

`scripts/embeddings.py` trains three dense-representation models side by side
on the preprocessed tokens:

| Model | Algorithm | Epochs | Notes |
|---|---|---|---|
| Word2Vec CBOW | word from context | 5 | collapses if trained longer on this corpus |
| Word2Vec skip-gram | context from word | 15 | cleanest neighbours, best class separation |
| FastText | skip-gram + char n-grams | 5 | the only one that can vectorize unseen words |

- dim=100, window=5, min_count=2, seed=42, workers=1, and gensim's
  vector-initialisation hash pinned to SHA-256 → fully reproducible runs.
- Head-to-head sections in the report: vocabulary coverage, **out-of-vocabulary
  handling** (`dissapointed` → KeyError under Word2Vec, nearest `disappointed`
  under FastText), nearest-neighbour sanity lists, class-centroid geometry,
  prototype tweets, and mean pairwise tweet similarity per sentiment class.
- Honest finding: ~700 short tweets teach solid geometry only for frequent
  sentiment words; rare-word neighbours stay noisy (see §10 of the report).

Outputs: `data/processed/{word2vec_cbow,word2vec_sg,fasttext}.model`,
`data/processed/word_vectors*.csv` (all three models' word vectors),
`data/processed/doc_vectors*.csv` (mean-pooled tweet vectors, classifier-ready),
and `reports/embeddings_report*.txt`.

## Outputs

| File | Contents |
|---|---|
| `data/augmented_corpus.csv` | 698 rows — originals plus augmented variants |
| `data/cleaned_corpus_augmented.csv` | The augmented corpus, preprocessed |
| `data/processed/` | Tokenized/lemmatized corpus, count matrices, vocabularies, embedding models and vector CSVs |
| `data/text_processing/` | Self-contained data tree of the hardened v2 pipeline (raw → processed → augmented → embeddings) |
| `reports/*.txt` | Stage-by-stage output on real tweets, agreement, augmentation safety, vectorization and embedding comparisons |
