import random

import pandas as pd
from nltk.corpus import stopwords, wordnet
from textattack.augmentation import Augmenter
from textattack.transformations import WordDeletion

INPUT_CSV = "data/text_processing/processed/tweets_preprocessed.csv"
OUTPUT_CSV = "data/text_processing/augmented/tweets_augmented.csv"
VARIANT_SETS = ["swap", "insert", "delete"]
VARIANTS_PER_TECHNIQUE = 2
MIN_TOKENS = 3
MAX_ATTEMPTS = 5

random.seed(42)

NEGATIONS = {"not", "no", "never", "nor", "cannot"}
STOPWORDS = set(stopwords.words("english")) | {"rt", "via", "im", "u", "ur", "amp", "get", "got", "go", "com", "not", "no", "never", "nor", "cannot"}
BLOCKED = {"penis", "cock", "fuck", "shit", "bitch", "ass", "damn", "hell", "slut", "whore", "pussy", "dick", "crap", "asshole", "bastard"}

DELETE_AUGMENTER = Augmenter(
    transformation=WordDeletion(), transformations_per_example=1
)


def clean_label(label):
    return str(label).split("#")[0]


def synonyms_for(word):
    candidates = []
    for synset in wordnet.synsets(word):
        for lemma in synset.lemmas():
            name = lemma.name().lower().replace("_", " ")
            if (
                name.isalpha()
                and name != word
                and len(name) > 2
                and name not in STOPWORDS
                and name not in BLOCKED
            ):
                candidates.append(name)
    return candidates


def random_swap(tokens):
    swappable = [i for i, w in enumerate(tokens) if w not in NEGATIONS]
    if len(swappable) < 2:
        return tokens
    i, j = random.sample(swappable, 2)
    tokens[i], tokens[j] = tokens[j], tokens[i]
    return tokens


def random_insert(tokens):
    if not tokens:
        return tokens
    for _ in range(MAX_ATTEMPTS):
        word = random.choice(tokens)
        candidates = synonyms_for(word)
        if candidates:
            out = tokens.copy()
            out.insert(random.randint(0, len(tokens)), random.choice(candidates))
            return out
    return tokens


def random_delete(tokens):
    source_negs = {w for w in tokens if w in NEGATIONS}
    for _ in range(MAX_ATTEMPTS):
        candidate = DELETE_AUGMENTER.augment(" ".join(tokens))[0]
        candidate_tokens = candidate.split()
        if candidate != " ".join(tokens) and source_negs <= set(candidate_tokens):
            return candidate_tokens
    non_neg = [i for i, w in enumerate(tokens) if w not in NEGATIONS]
    if not non_neg:
        return tokens
    i = random.choice(non_neg)
    return tokens[:i] + tokens[i + 1:]


def main():
    df = pd.read_csv(INPUT_CSV)
    out_rows = []
    skipped = 0
    for _, row in df.iterrows():
        tokens = str(row["final_tokens"]).split()
        if len(tokens) < MIN_TOKENS:
            skipped += 1
            continue
        label = clean_label(row["label"])
        meta = {"source_id": row["source_id"], "entity": row["entity"], "label": label}
        out_rows.append({**meta, "technique": "original", "augmented_text": " ".join(tokens)})
        for _ in range(VARIANTS_PER_TECHNIQUE):
            swapped = " ".join(random_swap(tokens.copy()))
            out_rows.append({**meta, "technique": "swap", "augmented_text": swapped})
        for _ in range(VARIANTS_PER_TECHNIQUE):
            inserted = " ".join(random_insert(tokens.copy()))
            out_rows.append({**meta, "technique": "insert", "augmented_text": inserted})
        for _ in range(VARIANTS_PER_TECHNIQUE):
            deleted = " ".join(random_delete(tokens.copy()))
            out_rows.append({**meta, "technique": "delete", "augmented_text": deleted})

    out = pd.DataFrame(out_rows)
    before_dedup = len(out)
    out = out.drop_duplicates(subset=["source_id", "augmented_text"])
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"tweets processed: {len(df) - skipped} (skipped {skipped} with <{MIN_TOKENS} tokens)")
    print(f"output rows: {len(out)} ({before_dedup - len(out)} exact duplicates removed)")
    print(f"per technique: {out['technique'].value_counts().to_dict()}")
    print(f"labels: {sorted(out['label'].unique())}")


if __name__ == "__main__":
    main()