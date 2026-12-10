"""
Stream reviews into Kafka as a live review feed would arrive: at random
intervals (Poisson arrivals) around an average rate, and, with --loop, without
end: after the last review it reshuffles the file and starts again.

Reads a CSV with a text column and, optionally, label, title, company, category
and stars columns: data/trustpilot_reviews.csv (the default, written by
src/fetch_reviews.py) or data/test.csv (labelled tweets).

Usage:
    python src/producer.py                       # once through, 10 reviews per second on average
    python src/producer.py --loop                # keep streaming until Ctrl-C
    python src/producer.py --rate 50 --limit 2000
    python src/producer.py --steady              # fixed intervals instead of random ones
    python src/producer.py --csv data/test.csv   # the tweet test set
"""
import argparse
import csv
import json
import random
import time
import warnings
from pathlib import Path

from kafka import KafkaProducer

# kafka-python warns about plain-function serializers; they still work.
warnings.filterwarnings("ignore", message="value_serializer does not implement")

TOPIC = "sentiment-topic"
DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "trustpilot_reviews.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--rate", type=float, default=10.0, help="average messages per second")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many messages")
    parser.add_argument("--loop", action="store_true",
                        help="start again (reshuffled) after the last message; stop with Ctrl-C")
    parser.add_argument("--steady", action="store_true",
                        help="send at fixed intervals instead of random (Poisson) ones")
    parser.add_argument("--quiet", action="store_true", help="don't print each message")
    args = parser.parse_args()

    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:args.limit]

    producer = KafkaProducer(
        bootstrap_servers="127.0.0.1:9092",
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )

    print(f"Streaming {len(rows)} messages from {args.csv.name} at {args.rate:g}/s"
          + (", looping" if args.loop else ""), flush=True)
    try:
        stream(producer, rows, args)
    except KeyboardInterrupt:
        pass
    finally:
        producer.flush()
        producer.close()
    print("Done.", flush=True)


def stream(producer, rows, args):
    rng = random.Random()
    due = time.perf_counter()
    i = 0
    while True:
        for row in rows:
            i += 1
            send(producer, row)
            if not args.quiet:
                print(f"[{i}] {row.get('company') or ''} {row['text'][:70]}")
            # Schedule the next message. Random gaps (exponential, mean 1/rate) give
            # the bursts and lulls of a real feed; tracking "due" keeps the average
            # rate exact instead of drifting.
            due += 1 / args.rate if args.steady else rng.expovariate(args.rate)
            time.sleep(max(0.0, due - time.perf_counter()))
        if not args.loop:
            return
        rows = rows[:]
        rng.shuffle(rows)


def send(producer, row):
    stars = row.get("stars")
    producer.send(TOPIC, value={
        "text": row["text"],
        "label": row.get("label") or None,
        "title": row.get("title") or None,
        "company": row.get("company") or None,
        "category": row.get("category") or None,
        "stars": int(stars) if stars else None,
    })


if __name__ == "__main__":
    main()
