"""
Build data/trustpilot_reviews.csv from the public "Trustpilot Reviews 123k"
dataset on Hugging Face (Kerassy/trustpilot-reviews-123k, MIT licence):
123,181 Trustpilot UK reviews of 1,680 companies, collected Dec 2024 - Jan 2025.

Live scraping (src/scraper.py) is refused by Trustpilot's bot protection
(HTTP 403), so this public dataset is the default source of review data.

The star rating is used as a weak label: 1-2 -> negative, 3 -> neutral,
4-5 -> positive. By default the script keeps the 6 companies with the most
reviews and samples up to 30 reviews per label from them (seed 42).

Usage:
    python src/fetch_reviews.py
    python src/fetch_reviews.py --companies 8 --per-label 50
"""
import argparse
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://huggingface.co/datasets/Kerassy/trustpilot-reviews-123k/"
       "resolve/main/trustpilot_reviews_2005.csv")
CACHE = ROOT / ".cache" / "trustpilot_reviews_123k.csv"
DEFAULT_OUT = ROOT / "data" / "trustpilot_reviews.csv"


def download():
    if CACHE.exists() and CACHE.stat().st_size > 0:
        return
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the dataset (about 130 MB) from Hugging Face...")
    tmp = CACHE.with_suffix(".part")
    with requests.get(URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        total, done = int(r.headers.get("content-length", 0)), 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / total:6.1%}", end="", flush=True)
    print()
    tmp.rename(CACHE)


def stars_to_label(stars):
    return "negative" if stars <= 2 else "neutral" if stars == 3 else "positive"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--companies", type=int, default=6,
                        help="keep the N companies with the most reviews")
    parser.add_argument("--per-label", type=int, default=30,
                        help="max reviews per label (negative / neutral / positive)")
    parser.add_argument("--max-chars", type=int, default=600,
                        help="skip very long reviews to keep the LLM fast")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    download()
    df = pd.read_csv(CACHE)
    df = df.dropna(subset=["review", "stars", "company"])
    df["stars"] = df["stars"].astype(int)
    df = df[df["stars"].between(1, 5)]
    df["text"] = (df["title"].fillna("").str.strip() + ". " + df["review"].str.strip()).str.strip(". ")
    df["text"] = df["text"].str.replace(r"\s+", " ", regex=True)
    df = df[df["text"].str.len().between(10, args.max_chars)]
    df["label"] = df["stars"].map(stars_to_label)

    top = df["company"].value_counts().head(args.companies).index
    df = df[df["company"].isin(top)]

    parts = [g.sample(min(len(g), args.per_label), random_state=args.seed)
             for _, g in df.groupby("label")]
    sample = pd.concat(parts).sample(frac=1, random_state=args.seed)
    out = pd.DataFrame({
        "label": sample["label"], "text": sample["text"], "brand": sample["company"],
        "stars": sample["stars"], "published": "",
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"Companies: {', '.join(top)}")
    print(f"Saved {len(out)} reviews to {args.out} "
          f"({out['label'].value_counts().to_dict()})")


if __name__ == "__main__":
    main()
