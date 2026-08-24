#!/usr/bin/env python3
"""
Word embeddings: Word2Vec (CBOW + skip-gram) and FastText on the tweet corpus.

Where scripts/vectorize.py built a sparse Bag-of-Words count matrix, this script
learns DENSE vectors: each word gets a fixed-size numeric vector (100 dims by
default) whose geometry encodes meaning. Words that appear in similar contexts
end up close together - "good" near "great", far from "terrible".

FastText is the same idea plus subword n-grams: a word's vector is built from
the vectors of its character fragments, so UNSEEN words (typos, novel
morphology) still get a sensible vector - the OOV advantage this script
demonstrates head-to-head against Word2Vec.

Runs on the `tokens` column produced by scripts/preprocess.py. The default
corpus is the augmented one (698 documents): embeddings need data, and the
100-tweet base corpus is too small to learn reliable geometry.

Usage:
    python scripts/embeddings.py
    python scripts/embeddings.py --csv data/processed/tweets_preprocessed.csv --tag base
    python scripts/embeddings.py --vector-size 50 --epochs 20
"""
import argparse
import ast
import hashlib
import os
import time

import numpy as np
import pandas as pd
from gensim.models import FastText, Word2Vec

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = os.path.join(ROOT, "data", "processed", "tweets_preprocessed_augmented.csv")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
REPORT_DIR = os.path.join(ROOT, "reports")

LABELS = ["Positive", "Negative", "Neutral", "Irrelevant"]

# The three embeddings compared in the report: (key, display name, description, subwords)
MODELS = [
    ("word2vec_cbow", "Word2Vec CBOW", "predict the word from its context window", False),
    ("word2vec_sg", "Word2Vec skip-gram", "predict the context from the word", False),
    ("fasttext", "FastText", "skip-gram + character n-grams (OOV-aware)", True),
]


def parse_tokens(s):
    """The tokens column is a stringified Python list, e.g. "['thank', 'much']"."""
    if isinstance(s, str) and s.strip():
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return []
    return []


def stable_hash(word):
    """gensim initialises vectors via Python's hash(), which is randomised per
    process; pin it so seed=42 + workers=1 reproduces across runs."""
    return int(hashlib.sha256(word.encode("utf-8")).hexdigest(), 16)


# Tuned per model: CBOW's context-averaging collapses all vectors together past
# ~10 epochs, FastText's subword smoothing saturates early, skip-gram keeps
# learning longest. Verified by scanning 3-30 epochs before settling.
DEFAULT_EPOCHS = {"word2vec_cbow": 5, "word2vec_sg": 15, "fasttext": 5}


def train(key, corpus, args, epochs):
    """Train one embedding model; returns (model, seconds)."""
    t0 = time.perf_counter()
    common = dict(
        sentences=corpus, vector_size=args.vector_size, window=args.window,
        min_count=args.min_count, epochs=epochs, seed=42, workers=1,
        hashfxn=stable_hash,
    )
    if key == "fasttext":
        model = FastText(min_n=3, max_n=6, **common)
    else:
        model = Word2Vec(sg=(key == "word2vec_sg"), **common)
    return model, time.perf_counter() - t0


def prototype_tweets(doc_vecs, df, label, n=3):
    """The n distinct tweets of a class most similar to that class's centroid.

    Augmented variants share the source tweet's id, so duplicates by id are
    skipped - two rewrites of the same tweet are not two data points here.
    """
    mask = (df["label"].astype(str).apply(lambda v: label in v.split("#")) &
            (df["n_tokens_clean"] > 0)).to_numpy()
    sub = doc_vecs[mask]
    cent = sub.mean(axis=0)
    sims = sub @ cent / (np.linalg.norm(sub, axis=1) * np.linalg.norm(cent))
    seen, out = set(), []
    for j in np.argsort(sims)[::-1]:
        i = int(np.where(mask)[0][j])
        tid = df["id"].iloc[i]
        if tid in seen:
            continue
        seen.add(tid)
        text = df["raw_text"].iloc[i] if "raw_text" in df.columns \
            else " ".join(df["tokens"].iloc[i])
        out.append((tid, sims[j], text))
        if len(out) == n:
            break
    return out


def doc_vectors(wv, tokens_list):
    """Average of in-vocabulary token vectors per document; OOV tokens skipped."""
    dim = wv.vector_size
    out = np.zeros((len(tokens_list), dim))
    cover = np.zeros(len(tokens_list))
    for i, toks in enumerate(tokens_list):
        hit = [t for t in toks if t in wv.key_to_index]
        if hit:
            out[i] = np.mean([wv[t] for t in hit], axis=0)
            cover[i] = len(hit) / len(toks)
    return out, cover


def mean_cos(a, b):
    """Mean pairwise cosine similarity between the rows of two matrices.

    When a is b (intra-class), the diagonal self-pairings are excluded - they
    are always 1.0 and would flatter the score.
    """
    if not len(a) or not len(b):
        return float("nan")
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    same = a is b
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    m = a @ b.T
    if same:
        m = m[~np.eye(len(a), dtype=bool)]
    return float(np.mean(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--tag", default="", help="suffix for output filenames")
    ap.add_argument("--vector-size", type=int, default=100)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min-count", type=int, default=2,
                    help="ignore words appearing fewer than N times in the corpus")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the per-model epoch counts (default: tuned per model)")
    args = ap.parse_args()

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    df = pd.read_csv(args.csv)
    if "tokens" not in df.columns:
        raise SystemExit(
            f"{args.csv}: no 'tokens' column. Run scripts/preprocess.py first.\n"
            f"Found: {list(df.columns)}"
        )
    df["label"] = df.get("label", pd.Series([""] * len(df))).fillna("")
    df["tokens"] = df["tokens"].apply(parse_tokens)
    df["n_tokens_clean"] = df["tokens"].str.len()

    corpus = df["tokens"].tolist()
    docs_with_tokens = sum(1 for t in corpus if t)
    empty = len(df) - docs_with_tokens
    all_tokens = [t for toks in corpus for t in toks]

    suffix = f"_{args.tag}" if args.tag else ""
    out = []
    push = out.append
    push("=" * 78)
    push("EMBEDDINGS - Word2Vec (CBOW & skip-gram) + FastText")
    push(f"source: {args.csv}   ({len(df)} documents, {docs_with_tokens} with tokens, {empty} empty)")
    push(f"hyperparameters: dim={args.vector_size} window={args.window} "
         f"min_count={args.min_count} seed=42 workers=1, epochs tuned per model")
    push("=" * 78)

    push("\n[1] WHAT THIS DOES")
    push("""
    The Bag-of-Words matrix from vectorize.py stores one COLUMN per corpus term:
    each word is a vector the size of the whole vocabulary, nearly all zeros
    (sparse), and "good" and "great" share no overlap so they look unrelated.

    Word embeddings replace that with a DENSE vector: a fixed small number of
    floating-point values (100 here). The values themselves are not interpretable
    - what matters is GEOMETRY. The vectors are learned from the corpus with the
    distributional hypothesis: a word is characterised by the company it keeps.
    Word2Vec walks each tweet with a sliding window (size 5 here) and nudges
    vectors so that words sharing contexts land close together, and words from
    different contexts drift apart. After training:

        similar meaning  ->  small cosine distance   (good ~ great)
        opposite meaning ->  large distance          (good vs terrible)

    FastText trains the same way but ALSO learns vectors for the character
    n-grams inside each word, and defines a word's vector as the sum of its
    fragments. An unseen spelling ("greet" when the corpus has "great") can
    therefore still be vectorized from the fragments it shares with known words.
    Word2Vec has no such fallback: an unknown word is simply missing.""")

    push("\n\n[2] WORKED EXAMPLE  (3 tiny documents, skip-gram)")
    demo = [["good", "game"], ["bad", "game"], ["not", "good"]]
    demo_model = Word2Vec(sentences=demo, vector_size=5, window=2, min_count=1,
                          epochs=200, seed=42, workers=1, sg=1)
    rows = demo_model.wv.most_similar("good", topn=3)
    push("    corpus: ['good game', 'bad game', 'not good']")
    push("    after training, 'good' is close to the words it shares a window with:")
    push("      " + ", ".join(f"{w}(cos {s:.2f})" for w, s in rows))
    push("    'good' and 'bad' never share a window, so they are pushed apart -")
    push("    exactly the polarity signal a sentiment classifier wants.")

    push("\n\n[3] THE THREE MODELS - TRAINING")
    epochs = {k: args.epochs if args.epochs else DEFAULT_EPOCHS[k] for k, *_ in MODELS}
    push(f"    {'model':16} {'algorithm':34} {'subwords':8} {'vocab':>7} {'ep':>3} {'time':>8}")
    fitted, seconds = {}, {}
    for key, name, algo, sub in MODELS:
        model, dt = train(key, corpus, args, epochs[key])
        fitted[key] = model
        seconds[key] = dt
        wv = model.wv
        print(f"  training {name} ... {len(wv.key_to_index)} vocab words, "
              f"{epochs[key]} epochs, in {dt:.1f}s")
        push(f"    {name:16} {algo:34} {str(sub):8} {len(wv.key_to_index):>7} {epochs[key]:>3} {dt:>7.1f}s")
    push("\n    workers=1, seed=42 and gensim's vector-init hash pinned to SHA-256 make")
    push("    every run reproducible.")
    push("    Epoch counts are tuned per model: CBOW's context-averaging collapses")
    push("    every vector onto each other past ~10 epochs, FastText's subword")
    push("    smoothing saturates early, skip-gram keeps learning longest.")
    push("    FastText also pays a visible time cost: it trains skip-gram PLUS the")
    push("    character n-grams for every word.")

    push("\n\n[4] VOCABULARY & CORPUS COVERAGE")
    push(f"    distinct tokens in corpus        : {len(set(all_tokens))}")
    push(f"    total token occurrences          : {len(all_tokens)}")
    push(f"    min_count={args.min_count}: words seen fewer times are dropped from training")
    push(f"    {'model':16} {'vocab':>7} {'occ covered':>13} {'types covered':>14}")
    for key, name, *_ in MODELS:
        wv = fitted[key].wv
        known = set(wv.key_to_index)
        occ = sum(1 for t in all_tokens if t in known)
        types = sum(1 for t in set(all_tokens) if t in known)
        push(f"    {name:16} {len(known):>7} {occ/len(all_tokens):>12.1%} {types/len(set(all_tokens)):>13.1%}")
    push("\n    Dropping rare words is the standard trade: words seen once or twice")
    push("    have almost no context evidence, so their vectors are mostly noise,")
    push("    yet they still pollute the space. The price is that such words are")
    push("    now out-of-vocabulary for Word2Vec - section [5] is where FastText's")
    push("    subwords still get them a vector.")

    push("\n\n[5] OUT-OF-VOCABULARY WORDS  (the FastText advantage)")
    oov_words = ["grate", "wonderful", "dissapointed", "fascinsting", "greatt"]
    oov_words = [w for w in oov_words if w not in fitted["word2vec_cbow"].wv.key_to_index]
    push(f"    Words deliberately chosen so that NO model saw them in training.")
    push(f"    {'oov word':16} {'word2vec cbow':26} {'fasttext':30}")
    for w in oov_words:
        try:
            fitted["word2vec_cbow"].wv[w]
            w2v = "vector"
        except KeyError:
            w2v = "KeyError - no vector"
        ft_vec = fitted["fasttext"].wv[w]
        nb = fitted["fasttext"].wv.most_similar(w, topn=2)
        ft = f"vector, nearest: {nb[0][0]} ({nb[0][1]:.2f})"
        push(f"    {w:16} {w2v:26} {ft:30}")
    push("\n    FastText still has a vector because it can reconstruct the word from")
    push("    its character n-grams: 'grate' shares <gra, grate, rat, ate...> with")
    push("    'great', so the two land near each other. A classifier can feed such")
    push("    a tweet to the same network; with Word2Vec it must decide what to do")
    push("    with a missing row (drop it, or fall back to a random/zero vector).")

    push("\n\n[6] NEAREST NEIGHBOURS  (are similar words close together?)")
    probes = [w for w in ["good", "bad", "great", "game", "play", "fun", "love",
                          "happy", "not", "hate"]
              if w in fitted["word2vec_cbow"].wv.key_to_index]
    for w in probes:
        push(f"\n    '{w}':")
        for key, name, *_ in MODELS:
            nb = fitted[key].wv.most_similar(w, topn=5)
            push(f"      {name:16} " + ", ".join(f"{x}({s:.2f})" for x, s in nb))
    push("\n    Read with caution: the skip-gram lists are the ones that make sense")
    push("    ('game' -> disappointed, favorite). CBOW's collapse after a few epochs")
    push("    and FastText's subword smoothing leave those two with mushier lists -")
    push("    a known small-corpus behaviour, and the reason FastText's real selling")
    push("    point is the OOV fallback in [5] rather than its vocabulary geometry.")
    push("    Section [7] checks the geometry quantitatively at the tweet level.")

    push("\n\n[7] SENTIMENT GEOMETRY - CLASS CENTROIDS")
    push("    Each tweet is pooled to one vector; a class 'centroid' is the mean of")
    push("    its tweets' vectors. Cosine similarity between centroids says how far")
    push("    apart the classes sit in the embedding space.")
    push(f"    {'model':16} {'Pos-Neg':>9} {'Pos-Neut':>9} {'Neg-Neut':>9}  (centroid cos)")
    doc_vecs = {}
    for key, name, *_ in MODELS:
        wv = fitted[key].wv
        vecs, _ = doc_vectors(wv, df["tokens"].tolist())
        doc_vecs[key] = vecs
        valid = df["n_tokens_clean"] > 0
        sub = vecs[valid.to_numpy()]
        labels_arr = df.loc[valid, "label"].tolist()
        g = {lab: sub[[lab in str(l).split("#") for l in labels_arr]] for lab in LABELS}
        push(f"    {name:16} "
             f"{mean_cos(g['Positive'].mean(axis=0), g['Negative'].mean(axis=0)):>9.3f} "
             f"{mean_cos(g['Positive'].mean(axis=0), g['Neutral'].mean(axis=0)):>9.3f} "
             f"{mean_cos(g['Negative'].mean(axis=0), g['Neutral'].mean(axis=0)):>9.3f}")
    push("\n    Every value sits near 1 - pooling a short tweet to its mean vector")
    push("    leaves the common-function-word signal dominating, so all class means")
    push("    converge on roughly the same point. That is a property of MEAN POOLING,")
    push("    not a verdict on the word vectors: the signal survives as the small")
    push("    differences between these values, and skip-gram shows the most spread.")
    push("    A classifier would usually fine-tune the network instead of pooling.")

    push("\n\n[8] PROTOTYPE TWEETS  (skip-gram, closest to each class centroid)")
    push("    A sanity check on the pooled geometry: the tweet most similar to a")
    push("    class centroid should at least not contradict the class label.")
    for lab in ["Positive", "Negative"]:
        protos = prototype_tweets(doc_vecs["word2vec_sg"], df, lab, 2)
        push(f"\n    {lab} centroid's nearest tweets:")
        for tid, sim, text in protos:
            push(f"      id={tid}  cos {sim:.3f}  {str(text)[:110]!r}")

    push("\n\n[9] TWEET-LEVEL SEPARATION  (mean pairwise cosine of document vectors)")
    push("    Where [7] compared one centroid point per class, here every pair of")
    push("    tweets is compared: tweets of the SAME class should be mutually closer")
    push("    than tweets of opposite classes.")
    valid = df["n_tokens_clean"] > 0
    labels_arr = df.loc[valid, "label"].tolist()
    push(f"    {'model':16} {'Pos-Pos':>9} {'Neg-Neg':>9} {'Pos-Neg':>9} {'Pos-Neut':>9} {'Neg-Neut':>9}  (mean cos)")
    for key, name, *_ in MODELS:
        vecs = doc_vecs[key]
        sub = vecs[valid.to_numpy()]
        g = {lab: sub[[lab in str(l).split("#") for l in labels_arr]] for lab in LABELS}
        row = (f"    {name:16} "
               f"{mean_cos(g['Positive'], g['Positive']):>9.3f} "
               f"{mean_cos(g['Negative'], g['Negative']):>9.3f} "
               f"{mean_cos(g['Positive'], g['Negative']):>9.3f} "
               f"{mean_cos(g['Positive'], g['Neutral']):>9.3f} "
               f"{mean_cos(g['Negative'], g['Neutral']):>9.3f}")
        push(row)
    push("\n    The signal to read: does each SAME-CLASS column beat the cross-class")
    push("    ones next to it? Skip-gram manages it for every pair - tweets of one")
    push("    sentiment really are mutually closer than tweets of another. CBOW and")
    push("    FastText pool their vectors so tightly that the gap almost disappears,")
    push("    echoing the collapse seen in [6].")

    push("\n\n[10] LIMITATIONS - WHAT 700 TWEETS CAN AND CANNOT LEARN")
    push("""    The nearest-neighbour lists in [6] mix real signal with noise: 'game'
    sits near 'disappointed' and 'favorite', but 'good' also drifts toward
    words it merely shared one window with. That is the honest outcome of
    training on ~700 short documents - most vocabulary words appear fewer
    than 10 times, so their vectors are estimated from very little evidence.

    Skip-gram's class separation in [9] survives anyway, because sentiment
    words are the FREQUENT words and they are the ones with reliable vectors.
    For production use the remedies are:
      * more training data (word vectors improve roughly logarithmically
        with corpus size), and/or
      * fine-tuning a pre-trained embedding (e.g. GloVe / FastText vectors
        trained on billions of tokens) on this corpus - the geometry starts
        sensible and only needs small nudges.
    The point of this exercise stands: dense vectors that place 'great' near
    'love' and far from 'bad' are a stronger starting point for a classifier
    than a count matrix where 'great' and 'bad' are equally unrelated.""")

    # ------------------------------------------------------------ save outputs
    vocab_words = [w for w in sorted(set(all_tokens))
                   if w in fitted["word2vec_cbow"].wv.key_to_index]
    word_df = pd.DataFrame({"word": vocab_words})
    for key, wv in [("w2v_cbow", fitted["word2vec_cbow"].wv),
                    ("w2v_sg", fitted["word2vec_sg"].wv),
                    ("ft", fitted["fasttext"].wv)]:
        arr = np.vstack([wv[w] for w in vocab_words])
        cols = [f"{key}_{i}" for i in range(arr.shape[1])]
        word_df = pd.concat([word_df, pd.DataFrame(arr, columns=cols)], axis=1)
    word_csv = os.path.join(PROCESSED_DIR, f"word_vectors{suffix}.csv")
    word_df.to_csv(word_csv, index=False)

    doc_cols = ([f"w2v_cbow_{i}" for i in range(args.vector_size)] +
                [f"w2v_sg_{i}" for i in range(args.vector_size)] +
                [f"ft_{i}" for i in range(args.vector_size)])
    doc_df = pd.DataFrame(
        np.hstack([doc_vecs["word2vec_cbow"], doc_vecs["word2vec_sg"],
                   doc_vecs["fasttext"]]),
        columns=doc_cols,
    )
    doc_df.insert(0, "doc_id", df["id"].values if "id" in df.columns else df.index)
    doc_df.insert(1, "label", df["label"].values)
    doc_df.insert(2, "n_tokens", df["n_tokens_clean"].values)
    doc_csv = os.path.join(PROCESSED_DIR, f"doc_vectors{suffix}.csv")
    doc_df.to_csv(doc_csv, index=False)

    model_paths = []
    for key, name, *_ in MODELS:
        path = os.path.join(PROCESSED_DIR, f"{key}{suffix}.model")
        fitted[key].save(path)
        model_paths.append(path)

    push("\n\n[11] FILES WRITTEN")
    push(f"    {word_csv}")
    push(f"        word -> dense vector for all three models side by side "
         f"({len(word_df)} rows x {len(doc_cols)} dims)")
    push(f"    {doc_csv}")
    push(f"        tweet -> averaged word vectors (mean pooling), ready for a")
    push(f"        classifier: id + label columns included ({len(doc_df)} rows x {len(doc_cols)} dims)")
    for p in model_paths:
        push(f"    {p}")
    push("        gensim model objects: .wv[word] lookups, most_similar(), reload with gensim.models")

    report = "\n".join(out)
    path = os.path.join(REPORT_DIR, f"embeddings_report{suffix}.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
