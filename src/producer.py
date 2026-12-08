"""
Stream the labelled Sentiment140 test set into Kafka, one tweet at a time.

Usage:
    python src/producer.py              # 1 message per second
    python src/producer.py --delay 0.2  # faster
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
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="CSV with label,text columns")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between messages")
    args = parser.parse_args()

    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    producer = KafkaProducer(
        bootstrap_servers="localhost:9092",
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    print(f"Streaming {len(rows)} tweets from {args.csv.name}")
    for i, row in enumerate(rows, start=1):
        # "label" is the human annotation; the consumer keeps it for evaluation.
        producer.send(TOPIC, value={"text": row["text"], "label": row["label"]})
        print(f"[{i}/{len(rows)}] ({row['label']}) {row['text'][:80]}")
        time.sleep(args.delay)

    producer.flush()
    producer.close()
    print("Done.")


if __name__ == "__main__":
    main()
