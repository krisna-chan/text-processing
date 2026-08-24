import contractions
import nltk
import pandas as pd
import re
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer

INPUT_CSV = "data/text_processing/raw/annotated_tweets.csv"
OUTPUT_FINAL = "data/text_processing/processed/tweets_preprocessed.csv"
OUTPUT_STAGES = "data/text_processing/processed/preprocessing_stages.csv"

NEGATIONS = {"not", "no", "never", "nor", "cannot"}
STOPWORDS = (set(stopwords.words("english")) | {"rt", "via", "im", "u", "ur", "amp", "get", "got", "go", "com"}) - NEGATIONS
LEMMATIZER = WordNetLemmatizer()
TOKENIZER = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u201C\u201D]")
NOISE_RE = re.compile(r"[/=&…]")
ALNUM_RE = re.compile(r"[a-z0-9]")
WORDNET_POS = {"J": "a", "N": "n", "V": "v", "R": "r"}


def clean_text(text):
    text = contractions.fix(text)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = URL_RE.sub(" ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.replace("#", "")
    text = EMOJI_RE.sub(" ", text)
    text = re.sub(r"[.!?]+", " . ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def filter_tokens(tokens):
    return [t for t in tokens if ALNUM_RE.search(t) and not NOISE_RE.search(t)]


def lemmatize_tokens(tokens, cased_text, entities):
    cased_tokens = TweetTokenizer(preserve_case=True).tokenize(cased_text)
    protected = {w.lower() for w, tag in pos_tag(cased_tokens) if tag in ("NNP", "NNPS")}
    for entity in entities:
        protected.update(re.findall(r"\w+", entity.lower()))
    tagged = pos_tag(tokens)
    return [
        w if w in protected else LEMMATIZER.lemmatize(w, pos=WORDNET_POS.get(tag[0], "n"))
        for w, tag in tagged
    ]


def tokenize(text):
    return TOKENIZER.tokenize(text)


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def preprocess(text, entities):
    stage_clean = clean_text(text)
    stage_tokens = filter_tokens(tokenize(stage_clean))
    stage_no_stop = remove_stopwords(stage_tokens)
    stage_lemmas = lemmatize_tokens(stage_no_stop, text, entities)
    return stage_clean, stage_tokens, stage_no_stop, stage_lemmas


def main():
    df = pd.read_csv(INPUT_CSV)
    stage_rows = []
    final_rows = []
    for _, row in df.iterrows():
        original = str(row["text"])
        clean, tokens, no_stop, lemmas = preprocess(original, [str(row["entity"])])
        expanded = contractions.fix(original).lower()
        stage_rows.append(
            {
                "source_id": row["source_id"],
                "label": row["label"],
                "original": original,
                "cleaned": clean,
                "contractions_expanded": expanded,
                "tokenized": " ".join(tokens),
                "after_stopwords": " ".join(no_stop),
                "after_lemmatization": " ".join(lemmas),
            }
        )
        final_rows.append(
            {
                "source_id": row["source_id"],
                "entity": row["entity"],
                "label": row["label"],
                "original_text": original,
                "clean_text": clean,
                "final_tokens": " ".join(lemmas),
                "token_count": len(tokens),
                "final_token_count": len(lemmas),
            }
        )

    stages = pd.DataFrame(stage_rows)
    final = pd.DataFrame(final_rows)
    stages.to_csv(OUTPUT_STAGES, index=False)
    final.to_csv(OUTPUT_FINAL, index=False)

    print(f"processed {len(final)} tweets -> {OUTPUT_FINAL} and {OUTPUT_STAGES}")
    print(
        f"avg tokens before: {final['token_count'].mean():.1f} | after: {final['final_token_count'].mean():.1f}"
    )
    print("\n=== stage example (first 3 tweets) ===")
    for i in range(3):
        s = stages.iloc[i]
        print(f"\n[{s['source_id']}] label={s['label']}")
        print(f"  raw               : {s['original'][:80]}")
        print(f"  cleaned+contracted: {s['contractions_expanded'][:80]}")
        print(f"  tokenized         : {s['tokenized'][:80]}")
        print(f"  stopwords removed : {s['after_stopwords'][:80]}")
        print(f"  lemmatized        : {s['after_lemmatization'][:80]}")


if __name__ == "__main__":
    main()