"""
Data loading and text preprocessing for the Multi-Domain Sentiment Dataset.

Design decisions (Decision -> Reason):
- Use review_text ONLY as model input. Reason: labels were derived from the star
  rating, so feeding rating/category/product_name would leak the answer.
- Light cleaning only. Reason: reviews contain legitimate brand/product names,
  slang and technical terms; aggressive normalisation (e.g. auto spell-check)
  would corrupt real signal. We lowercase, strip HTML/URLs, expand common
  contractions, and collapse whitespace -- nothing that destroys meaning.
- Deduplicate exact review texts. Reason: 138 texts repeat (284 rows); keeping
  them risks the same review landing in both train and test (leakage).
"""
import re
import glob
import os
import html
import pandas as pd

# A small, transparent contraction map. We expand these because "don't" and
# "do not" should map to the same tokens; we keep the list short and readable.
CONTRACTIONS = {
    "won't": "will not", "can't": "cannot", "n't": " not",
    "'re": " are", "'s": " is", "'d": " would", "'ll": " will",
    "'ve": " have", "'m": " am",
}

URL_RE = re.compile(r"http\S+|www\.\S+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
MULTISPACE_RE = re.compile(r"\s+")
# Keep letters, digits, spaces and a few sentiment-bearing marks (! ? ' ).
KEEP_RE = re.compile(r"[^a-z0-9!?'\s]")


def clean_text(text: str) -> str:
    """Apply the light, documented cleaning pipeline to one review string."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)          # &amp; -> &, etc.
    text = HTML_TAG_RE.sub(" ", text)   # strip stray HTML tags
    text = URL_RE.sub(" ", text)        # drop URLs (not sentiment signal)
    text = text.lower()
    for k, v in CONTRACTIONS.items():   # expand contractions
        text = text.replace(k, v)
    text = KEEP_RE.sub(" ", text)       # remove odd punctuation/symbols
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def load_labeled(data_dir: str) -> pd.DataFrame:
    """Load all *_positive_review.csv / *_negative_review.csv into one frame."""
    files = sorted(glob.glob(os.path.join(data_dir, "*_positive_review.csv")) +
                   glob.glob(os.path.join(data_dir, "*_negative_review.csv")))
    frames = []
    for f in files:
        df = pd.read_csv(f)
        base = os.path.basename(f)
        df["sentiment"] = "positive" if "positive" in base else "negative"
        df["category"] = base.replace("_positive_review.csv", "").replace(
            "_negative_review.csv", "")
        frames.append(df[["review_text", "rating", "sentiment", "category"]])
    return pd.concat(frames, ignore_index=True)


def build_clean_dataset(data_dir: str, min_words: int = 2):
    """Return (clean_df, report) where report documents every removal."""
    raw = load_labeled(data_dir)
    report = {"original_rows": len(raw)}

    # 1) clean text
    raw["clean_text"] = raw["review_text"].apply(clean_text)

    # 2) remove empty / near-empty (outlier rule: < min_words meaningful tokens)
    word_counts = raw["clean_text"].str.split().apply(len)
    too_short = word_counts < min_words
    report["removed_too_short"] = int(too_short.sum())
    df = raw[~too_short].copy()

    # 3) deduplicate on cleaned text (labels never conflict -> safe)
    before = len(df)
    df = df.drop_duplicates(subset="clean_text").reset_index(drop=True)
    report["removed_duplicates"] = before - len(df)

    # 4) label encoding: negative=0, positive=1 (documented, reproducible)
    df["label"] = (df["sentiment"] == "positive").astype(int)

    report["final_rows"] = len(df)
    report["final_positive"] = int((df["label"] == 1).sum())
    report["final_negative"] = int((df["label"] == 0).sum())
    return df, report


if __name__ == "__main__":
    data_dir = os.environ.get("DATA_DIR", "/mnt/project")
    df, report = build_clean_dataset(data_dir)
    os.makedirs("/home/claude/sentiment/data", exist_ok=True)
    df.to_csv("/home/claude/sentiment/data/clean.csv", index=False)
    print("=== CLEANING REPORT ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    print("\nLabel map: negative=0, positive=1")
    print("Saved -> data/clean.csv")
