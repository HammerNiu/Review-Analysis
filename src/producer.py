"""
Stream a labelled CSV into Kafka, one message at a time.

The CSV needs `label` and `text` columns. Trustpilot CSVs written by
src/scraper.py also have `brand` and `stars`, which are passed along.

Usage:
    python src/producer.py                                   # Sentiment140 test set, 1 msg/s
    python src/producer.py --delay 0.2                       # faster
    python src/producer.py --csv data/trustpilot_reviews.csv # scraped reviews
"""
import argparse
import csv
import json
import time
from pathlib import Path

from kafka import KafkaProducer

TOPIC = "sentiment-topic"
DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "sentiment140_sample.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help="CSV with label,text columns (and optionally brand,stars)")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between messages")
    parser.add_argument("--source", default=None,
                        help="source tag stored with each row; default: 'trustpilot' if the "
                             "CSV has a stars column, else 'sentiment140'")
    args = parser.parse_args()

    with open(args.csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        has_stars = "stars" in (reader.fieldnames or [])
        rows = list(reader)
    source = args.source or ("trustpilot" if has_stars else "sentiment140")

    producer = KafkaProducer(
        bootstrap_servers="localhost:9092",
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    print(f"Streaming {len(rows)} messages from {args.csv.name} (source={source})")
    for i, row in enumerate(rows, start=1):
        stars = row.get("stars")
        msg = {
            "text": row["text"],
            # Human annotation (Sentiment140) or star-derived label (Trustpilot);
            # the consumer keeps it for evaluation.
            "label": row.get("label") or None,
            "source": source,
            "brand": row.get("brand") or None,
            "stars": int(stars) if stars else None,
        }
        producer.send(TOPIC, value=msg)
        print(f"[{i}/{len(rows)}] ({msg['label']}) {row['text'][:80]}")
        time.sleep(args.delay)

    producer.flush()
    producer.close()
    print("Done.")


if __name__ == "__main__":
    main()
