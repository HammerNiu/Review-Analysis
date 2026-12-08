"""
Spark Structured Streaming consumer: reads messages (tweets or Trustpilot
reviews) from Kafka, labels each one with VADER (baseline) and Qwen (zero-shot),
and writes the results to PostgreSQL (for the dashboard) and to
results/predictions.csv (for src/evaluate.py).

Usage:
    python src/consumer.py      # start before the producer; Ctrl-C to stop

If PostgreSQL is not reachable, the consumer keeps running and writes the CSV only.
"""
import csv
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

# Make Spark's Python workers use this interpreter (the venv); otherwise they
# fall back to the system python3 and fail with PYTHON_VERSION_MISMATCH.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, udf
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructType

import db
import models

TOPIC = "sentiment-topic"
OUT_CSV = Path(__file__).resolve().parents[1] / "results" / "predictions.csv"
COLUMNS = ["true_label", "vader_label", "vader_score", "qwen_label", "text",
           "source", "brand", "stars"]

# One id per consumer run, so the dashboard can tell runs apart.
RUN_ID = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]

spark = (
    SparkSession.builder.appName("KafkaSparkSentiment")
    .master("local[*]")
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.13:4.2.1")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")
spark.sparkContext.addPyFile(models.__file__)  # ship models.py to the workers

schema = (
    StructType()
    .add("text", StringType())
    .add("label", StringType())
    .add("source", StringType())   # "sentiment140" or "trustpilot"
    .add("brand", StringType())    # Trustpilot company domain, empty for tweets
    .add("stars", IntegerType())   # Trustpilot star rating, null for tweets
)

scored = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", "localhost:9092")
    .option("subscribe", TOPIC)
    .option("startingOffsets", "latest")
    .load()
    .select(from_json(col("value").cast("string"), schema).alias("m"))
    .select(
        col("m.label").alias("true_label"),
        udf(models.vader_label, StringType())(col("m.text")).alias("vader_label"),
        udf(models.vader_score, DoubleType())(col("m.text")).alias("vader_score"),
        udf(models.qwen_label, StringType())(col("m.text")).alias("qwen_label"),
        col("m.text").alias("text"),
        col("m.source").alias("source"),
        col("m.brand").alias("brand"),
        col("m.stars").alias("stars"),
    )
)

# Start each run with a fresh output file.
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(COLUMNS)

pg = db.connect()  # None if Postgres is down


def write_batch(batch_df, batch_id):
    global pg
    rows = batch_df.collect()  # collect once: the Qwen UDF is slow
    if not rows:
        return
    rows = [r.asDict() for r in rows]

    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow([r[c] if r[c] is not None else "" for c in COLUMNS])
            print(f"true={r['true_label'] or '-':<8} vader={r['vader_label'] or '-':<8} "
                  f"qwen={r['qwen_label'] or '-':<8} {(r['text'] or '')[:60]}")

    if pg is None:
        pg = db.connect()  # retry, in case Postgres came up after the consumer
    if pg is not None:
        try:
            db.insert_predictions(pg, RUN_ID, rows)
        except Exception as e:
            print(f"[postgres] insert failed, continuing with CSV only: {e}")
            pg = None


print(f"Run {RUN_ID}: listening on Kafka topic '{TOPIC}', writing to {OUT_CSV}"
      + (" and PostgreSQL" if pg else " (PostgreSQL not reachable)"))
spark_query = scored.writeStream.foreachBatch(write_batch).start()
spark_query.awaitTermination()
