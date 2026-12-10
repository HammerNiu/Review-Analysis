"""
Download the Trustpilot reviews dataset from Hugging Face and write the sample
that the producer streams (data/trustpilot_reviews.csv).

Dataset: Kerassy/trustpilot-reviews-123k (MIT licence): 123,181 English reviews
of 1,680 companies in 22 categories, with a 1-5 star rating.
https://huggingface.co/datasets/Kerassy/trustpilot-reviews-123k

The full file (130 MB) is cached in data/raw/, which git ignores. The sample is
shuffled with a fixed seed, so the stream mixes categories and companies the way
a live feed would. A "label" column derived from the stars (1-2 negative,
3 neutral, 4-5 positive) lets src/evaluate.py score the model on reviews too.

Usage:
    python src/fetch_reviews.py               # 10,000 reviews
    python src/fetch_reviews.py --n 50000
"""
import argparse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://huggingface.co/datasets/Kerassy/trustpilot-reviews-123k/resolve/main/"
       "trustpilot_reviews_2005.csv")
RAW_CSV = ROOT / "data" / "raw" / "trustpilot_reviews_123k.csv"
OUT_CSV = ROOT / "data" / "trustpilot_reviews.csv"


def star_label(stars):
    return "negative" if stars <= 2 else "neutral" if stars == 3 else "positive"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10_000, help="reviews in the sample")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not RAW_CSV.exists():
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, RAW_CSV)

    df = pd.read_csv(RAW_CSV)
    df = df.rename(columns={"review": "text"})
    # One line per review: some reviews contain stray carriage returns, which
    # would split a CSV row in two.
    for c in ("text", "title", "company", "category"):
        df[c] = df[c].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() > 0]
    df = df.sample(n=min(args.n, len(df)), random_state=args.seed)
    df["label"] = df["stars"].map(star_label)

    cols = ["category", "company", "stars", "label", "title", "text"]
    df[cols].to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} reviews ({df['company'].nunique()} companies, "
          f"{df['category'].nunique()} categories) to {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
