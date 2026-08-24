import argparse
import hashlib
import os
from collections import Counter

import numpy as np
import pandas as pd
from gensim.models import FastText, Word2Vec

INPUT_CSV = "data/text_processing/augmented/tweets_augmented.csv"
OUTPUT_DIR = "data/text_processing/embeddings"
VECTOR_SIZE = 100
WINDOW = 5
MIN_COUNT = 1
EPOCHS = 30
SEED = 42
SG = 1  # skip-gram: better rare-word quality than the CBOW default on small corpora

MODELS = {
    "word2vec": Word2Vec,
    "fasttext": FastText,
}

PROBE_WORDS = ("great", "good", "bad", "game")


def stable_hash(word):
    # gensim initializes vectors via Python's hash(), which is randomized per
    # process; pin it so seed=42 + workers=1 actually reproduces across runs.
    return int(hashlib.sha256(word.encode("utf-8")).hexdigest(), 16)


def read_docs(path):
    df = pd.read_csv(path).dropna(subset=["augmented_text"])
    docs = [str(text).split() for text in df["augmented_text"]]
    return df, docs


def train_model(model_name, docs):
    cls = MODELS[model_name]
    params = dict(
        sentences=docs,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        min_count=MIN_COUNT,
        sg=SG,
        workers=1,
        seed=SEED,
        epochs=EPOCHS,
        hashfxn=stable_hash,
    )
    if model_name == "fasttext":
        params["min_n"] = 3
        params["max_n"] = 6
    return cls(**params)


def doc_vector(model, tokens):
    # get_mean_vector routes OOV words through FastText's char n-gram vectors
    # instead of dropping them, and skips unrepresentable tokens rather than
    # returning all-zeros; pre/post normalization L2-scales each word and the mean.
    return model.wv.get_mean_vector(tokens, pre_normalize=True, post_normalize=True)


def sanity_check(model):
    lines = []
    for word in PROBE_WORDS:
        if word not in model.wv:
            continue
        neighbors = ", ".join(w for w, _ in model.wv.most_similar(word, topn=3))
        lines.append(f"nearest '{word}': {neighbors}")
    return lines


def main():
    parser = argparse.ArgumentParser(description="Train Word2Vec / FastText embeddings.")
    parser.add_argument("--input", default=INPUT_CSV, help="CSV with an augmented_text column")
    parser.add_argument("--outdir", default=OUTPUT_DIR, help="Where to write models and vectors")
    parser.add_argument("--model", choices=[*MODELS, "all"], default="all", help="Which embedding model to train")
    args = parser.parse_args()

    df, docs = read_docs(args.input)
    os.makedirs(args.outdir, exist_ok=True)
    print(f"docs: {len(docs)} | tokens: {sum(len(d) for d in docs)}")

    empty = sum(1 for d in docs if not d)
    if empty:
        print(f"warning: {empty} empty documents will get zero vectors")

    names = [args.model] if args.model != "all" else list(MODELS)
    for name in names:
        model = train_model(name, docs)
        model.save(os.path.join(args.outdir, f"{name}.model"))
        if name != "fasttext":
            # inference-only KeyedVectors; skipped for FastText because the
            # n-gram matrix would be duplicated (~800MB) alongside the .model
            model.wv.save(os.path.join(args.outdir, f"{name}.wv"))
        vectors = np.vstack([doc_vector(model, d) for d in docs]).astype(np.float32)
        np.save(os.path.join(args.outdir, f"tweets_{name}.npy"), vectors)
        print(f"{name}: vocab={len(model.wv)} dim={model.wv.vector_size} vectors={vectors.shape}")
        for line in sanity_check(model):
            print(f"  {line}")

    df[["source_id", "entity", "label", "technique", "augmented_text"]].to_csv(
        os.path.join(args.outdir, "tweets_rows.csv"), index=False
    )
    counts = Counter(df["label"])
    print(f"label distribution: {dict(counts)}")


if __name__ == "__main__":
    main()
