"""
Spark Structured Streaming consumer: reads tweets from Kafka, labels each one
with the pretrained MLlib model in models/sentiment_lr, and appends the results
to results/predictions.csv and to PostgreSQL (read by the dashboard,
src/dashboard.py). VADER labels are stored next to the MLlib labels so the
dashboard can compare the two live; they do not affect the MLlib prediction.

If PostgreSQL is not reachable, the consumer keeps running and writes the CSV only.

Usage:
    python src/consumer.py      # start before the producer; Ctrl-C to stop
"""
import csv
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

# Make Spark's Python workers use this interpreter (the venv); otherwise they
# fall back to the system python3 and fail with PYTHON_VERSION_MISMATCH.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import IntegerType, StringType, StructType
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import db
from evaluate import VADER_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
TOPIC = "sentiment-topic"
MODEL_DIR = ROOT / "models" / "sentiment_lr"
OUT_CSV = ROOT / "results" / "predictions.csv"
COLUMNS = ["true_label", "mllib_label", "text"]
EXTRA_COLUMNS = ["vader_label", "vader_score", "source", "brand", "stars"]

# One id per consumer run, so the dashboard can tell runs apart.
RUN_ID = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]

if not MODEL_DIR.exists():
    raise SystemExit(f"No model at {MODEL_DIR}.")

spark = (
    SparkSession.builder.appName("KafkaSparkSentiment")
    .master("local[*]")
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.2.1")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

sentiment_model = PipelineModel.load(str(MODEL_DIR))

schema = (
    StructType()
    .add("text", StringType())
    .add("label", StringType())
    .add("source", StringType())   # optional: where the message came from
    .add("brand", StringType())    # optional: company, for review data
    .add("stars", IntegerType())   # optional: star rating, for review data
)

tweets = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", "127.0.0.1:9092")
    .option("subscribe", TOPIC)
    .option("startingOffsets", "latest")
    .load()
    .select(from_json(col("value").cast("string"), schema).alias("m"))
    .select(col("m.text").alias("text"), col("m.label").alias("true_label"),
            col("m.source").alias("source"), col("m.brand").alias("brand"),
            col("m.stars").alias("stars"))
    .where(col("text").isNotNull())  # drop malformed messages
)

# Start each run with a fresh output file.
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(COLUMNS + EXTRA_COLUMNS)

vader = SentimentIntensityAnalyzer()
pg = db.connect()  # None if Postgres is down


def vader_label(score):
    # Same rule as src/evaluate.py.
    return ("positive" if score > VADER_THRESHOLD else
            "negative" if score < -VADER_THRESHOLD else "neutral")


def write_batch(batch_df, batch_id):
    global pg
    # The model is applied per micro-batch, on an ordinary (static) DataFrame.
    t0 = time.perf_counter()
    rows = (sentiment_model.transform(batch_df)
            .select(*COLUMNS, "source", "brand", "stars").collect())
    if not rows:
        return
    model_ms = (time.perf_counter() - t0) * 1000
    rows = [r.asDict() for r in rows]
    for r in rows:
        r["vader_score"] = vader.polarity_scores(r["text"])["compound"]
        r["vader_label"] = vader_label(r["vader_score"])

    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow([r[c] if r[c] is not None else "" for c in COLUMNS + EXTRA_COLUMNS])

    if pg is None:
        pg = db.connect()  # retry, in case Postgres came up after the consumer
    if pg is not None:
        try:
            db.insert_predictions(pg, RUN_ID, batch_id, rows)
        except Exception as e:
            print(f"[postgres] insert failed, continuing with CSV only: {e}")
            pg = None
    for r in rows[:20]:
        print(f"true={r['true_label'] or '-':<8} mllib={r['mllib_label']:<8} {r['text'][:60]}")
    if len(rows) > 20:
        print(f"... batch {batch_id}: {len(rows)} rows")
    print(f"batch {batch_id}: {len(rows)} rows, MLlib {model_ms:.0f} ms")
    sys.stdout.flush()


spark_query = tweets.writeStream.foreachBatch(write_batch).start()
# Printed once the query is running; run.py waits for this line.
print(f"Listening on Kafka topic '{TOPIC}' (run {RUN_ID}), writing to {OUT_CSV}"
      + (" and PostgreSQL" if pg else " (PostgreSQL not reachable)"), flush=True)
spark_query.awaitTermination()
