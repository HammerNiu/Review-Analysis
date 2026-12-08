"""
Collect public Trustpilot reviews for a few companies and save them as a
labelled CSV that src/producer.py can stream.

Trustpilot reviews have no sentiment labels, so the star rating is used as a
weak label: 1-2 stars -> negative, 3 -> neutral, 4-5 -> positive.

Usage:
    python src/scraper.py                                   # default brands, 2 pages each
    python src/scraper.py --brands www.starbucks.com www.nike.com --pages 3
    python src/scraper.py --balance 30                      # up to 30 reviews per label

Be polite: keep the page count small and the delay at a few seconds. Check
Trustpilot's terms of use before scraping, and keep the CSV for offline demos
so the pipeline does not depend on the site.
"""
import argparse
import csv
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.trustpilot.com/review/{brand}?page={page}"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "trustpilot_reviews.csv"
DEFAULT_BRANDS = [
    "www.starbucks.com", "www.mcdonalds.com", "www.nike.com",
    "www.adidas.com", "www.uber.com", "www.amazon.com",
]
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}
FIELDS = ["label", "text", "brand", "stars", "published"]


def stars_to_label(stars):
    if stars <= 2:
        return "negative"
    if stars == 3:
        return "neutral"
    return "positive"


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def parse_next_data(soup):
    """Trustpilot pages embed their data as JSON in <script id="__NEXT_DATA__">."""
    tag = soup.find("script", id="__NEXT_DATA__")
    if not tag or not tag.string:
        return None
    data = json.loads(tag.string)
    reviews = data.get("props", {}).get("pageProps", {}).get("reviews")
    if reviews is None:
        return None
    out = []
    for r in reviews:
        title, body = clean(r.get("title")), clean(r.get("text"))
        out.append({
            "stars": int(r.get("rating") or 0),
            "text": f"{title}. {body}" if title and body else (title or body),
            "published": (r.get("dates") or {}).get("publishedDate", ""),
        })
    return out


def parse_html(soup):
    """Fallback if the embedded JSON is missing: read the rendered review cards."""
    out = []
    for card in soup.select("[data-service-review-rating]"):
        try:
            stars = int(card["data-service-review-rating"])
        except (KeyError, ValueError):
            continue
        root = card.find_parent("article") or card.parent
        body = root.select_one("[data-service-review-text-typography]") if root else None
        title = root.select_one("[data-service-review-title-typography]") if root else None
        date = root.find("time") if root else None
        text = ". ".join(t for t in (clean(title and title.get_text()),
                                     clean(body and body.get_text())) if t)
        out.append({"stars": stars, "text": text,
                    "published": date.get("datetime", "") if date else ""})
    return out


def scrape_page(session, brand, page):
    resp = session.get(BASE_URL.format(brand=brand, page=page), headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        print(f"  {brand} page {page}: HTTP {resp.status_code}, skipping")
        return []
    soup = BeautifulSoup(resp.text, "html.parser")
    reviews = parse_next_data(soup)
    if reviews is None:
        reviews = parse_html(soup)
    return [r for r in reviews if r["text"] and 1 <= r["stars"] <= 5]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--brands", nargs="+", default=DEFAULT_BRANDS,
                        help="Trustpilot company domains, as in trustpilot.com/review/<domain>")
    parser.add_argument("--pages", type=int, default=2, help="pages per brand (about 20 reviews each)")
    parser.add_argument("--delay", type=float, default=3.0, help="seconds between requests")
    parser.add_argument("--balance", type=int, default=0,
                        help="if > 0, keep at most this many reviews per label (Trustpilot is "
                             "skewed towards 1 and 5 stars)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    session = requests.Session()
    rows, seen = [], set()
    for brand in args.brands:
        for page in range(1, args.pages + 1):
            try:
                reviews = scrape_page(session, brand, page)
            except requests.RequestException as e:
                print(f"  {brand} page {page}: {e}, skipping")
                reviews = []
            for r in reviews:
                key = (brand, r["text"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"label": stars_to_label(r["stars"]), "text": r["text"],
                             "brand": brand, "stars": r["stars"], "published": r["published"]})
            print(f"{brand} page {page}: {len(reviews)} reviews")
            if not reviews:
                break  # no more pages, or blocked
            time.sleep(args.delay + random.uniform(0, 1))

    if args.balance > 0:
        rng = random.Random(args.seed)
        by_label = defaultdict(list)
        for r in rows:
            by_label[r["label"]].append(r)
        rows = []
        for label_rows in by_label.values():
            rng.shuffle(label_rows)
            rows.extend(label_rows[:args.balance])
        rng.shuffle(rows)

    if not rows:
        raise SystemExit("No reviews collected (blocked or page layout changed). "
                         "Keep using an earlier CSV for the demo.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    counts = defaultdict(int)
    for r in rows:
        counts[r["label"]] += 1
    print(f"Saved {len(rows)} reviews to {args.out} ({dict(counts)})")


if __name__ == "__main__":
    main()
