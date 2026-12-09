"""
Score the pipeline's output (results/predictions.csv) against the human labels,
with VADER as the baseline: accuracy, per-class precision/recall/F1 and a
confusion matrix for each.

VADER is not part of the streaming pipeline. It is run here, on the same tweets,
only for comparison: a compound score above 0.1 is positive, below -0.1 is
negative, and anything else is neutral.

Usage:
    python src/evaluate.py
    python src/evaluate.py --csv some/other/predictions.csv
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LABELS = ("positive", "negative", "neutral")
DEFAULT_CSV = Path(__file__).resolve().parents[1] / "results" / "predictions.csv"
VADER_THRESHOLD = 0.1


def vader_labels(texts):
    analyzer = SentimentIntensityAnalyzer()
    labels = []
    for text in texts:
        c = analyzer.polarity_scores(text)["compound"]
        labels.append("positive" if c > VADER_THRESHOLD else
                      "negative" if c < -VADER_THRESHOLD else "neutral")
    return labels


def report(name, y_true, y_pred):
    n = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    print(f"\n=== {name} ===")
    print(f"Accuracy: {correct}/{n} = {correct / n:.1%}")

    f1s = []
    print(f"{'class':<10}{'precision':>10}{'recall':>8}{'f1':>7}{'support':>9}")
    for c in LABELS:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        pred_c = sum(p == c for p in y_pred)
        true_c = sum(t == c for t in y_true)
        prec = tp / pred_c if pred_c else 0.0
        rec = tp / true_c if true_c else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        print(f"{c:<10}{prec:>10.2f}{rec:>8.2f}{f1:>7.2f}{true_c:>9}")
    print(f"Macro-F1: {sum(f1s) / len(f1s):.3f}")

    cm = Counter(zip(y_true, y_pred))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(f"{'':<10}" + "".join(f"{c:>10}" for c in LABELS) + f"{'none':>8}")
    for t in LABELS:
        print(f"{t:<10}" + "".join(f"{cm[(t, p)]:>10}" for p in LABELS) + f"{cm[(t, '')]:>8}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--source", default=None, help="only score rows from this source")
    args = parser.parse_args()

    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["true_label"]]
    if args.source:
        rows = [r for r in rows if r.get("source", "sentiment140") == args.source]
    if not rows:
        raise SystemExit(f"No labelled rows in {args.csv}. Run the consumer and producer first.")
    y_true = [r["true_label"] for r in rows]

    report("VADER (baseline)", y_true, vader_labels(r["text"] for r in rows))
    report("MLlib model", y_true, [r["mllib_label"] for r in rows])


if __name__ == "__main__":
    main()
