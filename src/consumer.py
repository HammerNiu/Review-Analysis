"""
Spark Structured Streaming consumer: reads tweets from Kafka, labels each one
with the pretrained MLlib model in models/sentiment_lr, and appends the results
to results/predictions.csv.

Usage:
    python src/consumer.py      # start before the producer; Ctrl-C to stop
"""
import csv
import os
import sys
from pathlib import Path

# Make Spark's Python workers use this interpreter (the venv); otherwise they
# fall back to the system python3 and fail with PYTHON_VERSION_MISMATCH.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import StringType, StructType

ROOT = Path(__file__).resolve().parents[1]
TOPIC = "sentiment-topic"
MODEL_DIR = ROOT / "models" / "sentiment_lr"
OUT_CSV = ROOT / "results" / "predictions.csv"
COLUMNS = ["true_label", "mllib_label", "text"]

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

schema = StructType().add("text", StringType()).add("label", StringType())

tweets = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", "127.0.0.1:9092")
    .option("subscribe", TOPIC)
    .option("startingOffsets", "latest")
    .load()
    .select(from_json(col("value").cast("string"), schema).alias("m"))
    .select(col("m.text").alias("text"), col("m.label").alias("true_label"))
    .where(col("text").isNotNull())  # drop malformed messages
)

# Start each run with a fresh output file.
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerow(COLUMNS)


def write_batch(batch_df, batch_id):
    # The model is applied per micro-batch, on an ordinary (static) DataFrame.
    rows = sentiment_model.transform(batch_df).select(*COLUMNS).collect()
    if not rows:
        return
    with open(OUT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow([r[c] if r[c] is not None else "" for c in COLUMNS])
    for r in rows[:20]:
        print(f"true={r['true_label'] or '-':<8} mllib={r['mllib_label']:<8} {r['text'][:60]}")
    if len(rows) > 20:
        print(f"... batch {batch_id}: {len(rows)} rows")
    sys.stdout.flush()


spark_query = tweets.writeStream.foreachBatch(write_batch).start()
# Printed once the query is running; run.py waits for this line.
print(f"Listening on Kafka topic '{TOPIC}', writing to {OUT_CSV}", flush=True)
spark_query.awaitTermination()
