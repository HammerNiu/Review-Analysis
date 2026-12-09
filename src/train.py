"""
Train the Spark MLlib sentiment model on the Qwen-labelled training sample.

Included for reference only: this is the script that produced models/sentiment_lr.
It is not part of run.py and cannot run in this project as is, because it needs
files that are not included here: data/train_labeled.csv (20,000 tweets labelled
by Qwen3.6-35B-A3B), data/dev.csv (100 hand-labelled tweets) and models/word2vec
(Word2Vec pretrained on 1.6M tweets).

Pipeline: clean text -> features -> multinomial logistic regression. Feature groups
(choose with --features):
    word  TF-IDF of word unigrams and bigrams
    char  TF-IDF of character 3-grams (robust to "loove", "sooo", typos)
    w2v   average Word2Vec vector of the words, from models/word2vec
          (pretrained on 1.6M unlabelled tweets by pretrain_word2vec.py)

10% of the training sample is held out as a validation set to pick the
regularisation strength and to draw a learning curve; the final model is refit on
all of it, scored on the hand-labelled dev set and saved. The test set is not used.

Usage:
    python src/train.py                                  # all feature groups
    python src/train.py --features word --no-curve --model-dir /tmp/m
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import (IDF, CountVectorizer, IndexToString, NGram, RegexTokenizer,
                                SQLTransformer, StringIndexer, VectorAssembler, Word2VecModel)
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

ROOT = Path(__file__).resolve().parents[1]
W2V_DIR = ROOT / "models" / "word2vec"
FEATURE_GROUPS = ("word", "char", "w2v")
LABELS = ("positive", "negative", "neutral")
REG_PARAMS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
CURVE_FRACTIONS = [0.25, 0.5, 0.75, 1.0]

# Lower-case; replace URLs and @mentions with placeholders; shorten letters repeated
# 3+ times ("soooo" -> "soo"). Part of the saved model, so the consumer gets it too.
CLEAN_SQL = r"""
SELECT *, regexp_replace(
           regexp_replace(
             regexp_replace(lower(text), '(https?://|www\\.)\\S+', ' urltoken '),
           '@\\w+', ' usertoken '),
         '([a-z])\\1{2,}', '$1$1') AS clean_text
FROM __THIS__
"""


def text_stages():
    """Cleaning + word tokenisation, shared with pretrain_word2vec.py."""
    return [
        SQLTransformer(statement=CLEAN_SQL),
        # words (keeping "don't") plus ! and ? as tokens; no stop-word removal, since
        # the default list drops negations such as "not" and "no"
        RegexTokenizer(inputCol="clean_text", outputCol="words", gaps=False,
                       pattern=r"[a-z0-9']+|[!?]", toLowercase=False),
    ]


def build_pipeline(labels, reg_param, features, w2v_model=None):
    """Text -> predicted label. `labels` maps the LR's class indices back to strings."""
    stages, cols = text_stages(), []
    if "word" in features:
        stages += [
            NGram(n=2, inputCol="words", outputCol="bigrams"),
            CountVectorizer(inputCol="words", outputCol="tf_word", minDF=2),
            CountVectorizer(inputCol="bigrams", outputCol="tf_bigram", minDF=2),
            IDF(inputCol="tf_word", outputCol="idf_word"),
            IDF(inputCol="tf_bigram", outputCol="idf_bigram"),
        ]
        cols += ["idf_word", "idf_bigram"]
    if "char" in features:
        stages += [
            RegexTokenizer(inputCol="clean_text", outputCol="chars", gaps=False,
                           pattern=".", toLowercase=False),
            NGram(n=3, inputCol="chars", outputCol="char3"),
            CountVectorizer(inputCol="char3", outputCol="tf_char", minDF=5),
            IDF(inputCol="tf_char", outputCol="idf_char"),
        ]
        cols.append("idf_char")
    if "w2v" in features:
        stages.append(w2v_model)  # already fitted: words -> w2v (mean word vector)
        cols.append("w2v")
    return Pipeline(stages=stages + [
        VectorAssembler(inputCols=cols, outputCol="features"),
        LogisticRegression(featuresCol="features", labelCol="label_idx", family="multinomial",
                           regParam=reg_param, elasticNetParam=0.0, maxIter=200),
        IndexToString(inputCol="prediction", outputCol="mllib_label", labels=labels),
    ])


def dev_report(model, spark, path):
    """Accuracy and macro-F1 against the human labels of the dev set."""
    dev = spark.read.csv(str(path), header=True, multiLine=True, escape='"')
    rows = model.transform(dev).select("label", "mllib_label").collect()
    y = [(r["label"], r["mllib_label"]) for r in rows]
    f1s = []
    for c in LABELS:
        tp = sum(t == c and p == c for t, p in y)
        pred_c, true_c = sum(p == c for _, p in y), sum(t == c for t, _ in y)
        prec, rec = (tp / pred_c if pred_c else 0.0), (tp / true_c if true_c else 0.0)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    correct = sum(t == p for t, p in y)
    print(f"Dev set (human labels): accuracy {correct}/{len(y)} = {correct / len(y):.1%}, "
          f"macro-F1 {sum(f1s) / len(f1s):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=ROOT / "data" / "train_labeled.csv")
    parser.add_argument("--dev", type=Path, default=ROOT / "data" / "dev.csv")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "sentiment_lr")
    parser.add_argument("--features", default="word,char,w2v",
                        help=f"comma-separated subset of {','.join(FEATURE_GROUPS)}")
    parser.add_argument("--no-curve", action="store_true", help="skip the learning curve")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    features = [f.strip() for f in args.features.split(",") if f.strip()]
    bad = set(features) - set(FEATURE_GROUPS)
    if bad or not features:
        raise SystemExit(f"--features must be a subset of {FEATURE_GROUPS}, got {features}")

    spark = (SparkSession.builder.appName("TrainSentiment").master("local[*]")
             .config("spark.driver.memory", "4g").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    w2v_model = None
    if "w2v" in features:
        if not W2V_DIR.exists():
            raise SystemExit(f"No Word2Vec model at {W2V_DIR}. Run src/pretrain_word2vec.py first.")
        w2v_model = Word2VecModel.load(str(W2V_DIR))

    df = (spark.read.csv(str(args.train), header=True, multiLine=True, escape='"')
          .where(col("qwen_label").isin(*LABELS))
          .select("text", "qwen_label"))
    indexer = StringIndexer(inputCol="qwen_label", outputCol="label_idx").fit(df)
    labels = indexer.labels
    df = indexer.transform(df).cache()
    print(f"Features: {'+'.join(features)}. {df.count():,} labelled tweets:",
          {r["qwen_label"]: r["count"] for r in df.groupBy("qwen_label").count().collect()})

    train, val = df.randomSplit([0.9, 0.1], seed=args.seed)
    train.cache()
    val.cache()
    acc = MulticlassClassificationEvaluator(labelCol="label_idx", metricName="accuracy")
    f1 = MulticlassClassificationEvaluator(labelCol="label_idx", metricName="f1")

    def fit(data, reg):
        return build_pipeline(labels, reg, features, w2v_model).fit(data)

    def score(model):
        pred = model.transform(val)
        return acc.evaluate(pred), f1.evaluate(pred)

    print(f"\nRegularisation (train {train.count():,} / validation {val.count():,}, Qwen labels):")
    results = {}
    for reg in REG_PARAMS:
        results[reg] = score(fit(train, reg))
        print(f"  regParam={reg:<6} accuracy={results[reg][0]:.3f}  weighted-F1={results[reg][1]:.3f}")
    best = max(results, key=lambda r: results[r][1])
    print(f"Best regParam: {best}")

    if not args.no_curve:
        print("\nLearning curve (validation set fixed):")
        for frac in CURVE_FRACTIONS:
            sub = train if frac == 1.0 else train.sample(fraction=frac, seed=args.seed)
            a, f = score(fit(sub, best))
            print(f"  {sub.count():>6,} tweets  accuracy={a:.3f}  weighted-F1={f:.3f}")

    model = fit(df, best)
    print()
    dev_report(model, spark, args.dev)
    model.write().overwrite().save(str(args.model_dir))
    print(f"Final model ({'+'.join(features)}, regParam={best}, all {df.count():,} tweets) "
          f"saved to {args.model_dir}")
    spark.stop()


if __name__ == "__main__":
    main()
