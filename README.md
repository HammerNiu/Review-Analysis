# Real-Time Review Analysis

Kafka → Spark Structured Streaming → Spark MLlib → PostgreSQL → Streamlit dashboard

A producer streams labelled tweets into Kafka. A Spark Structured Streaming job labels each tweet with a pretrained Spark MLlib sentiment model and stores the results in PostgreSQL and a CSV. A Streamlit dashboard shows them live, side by side with a lexicon baseline (VADER), and an evaluation script scores both models against the human labels.

## Architecture

```
data/test.csv
        │  src/producer.py         {"text": ..., "label": ...}
        ▼
Kafka topic: sentiment-topic
        │  src/consumer.py         Spark Structured Streaming
        ▼
  MLlib model (models/sentiment_lr)   + VADER label for comparison
        ▼
PostgreSQL (predictions table) ──▶ src/dashboard.py  (Streamlit, http://localhost:8501)
results/predictions.csv        ──▶ src/evaluate.py   accuracy · per-class F1 · confusion matrices
```

| Component | Technology |
| --- | --- |
| Messaging | Kafka + Zookeeper (Docker Compose) |
| Stream processing | PySpark 4.2 Structured Streaming |
| Sentiment model | Spark MLlib pipeline (pretrained) |
| Baseline (comparison only) | VADER |
| Storage | PostgreSQL 16 (Docker Compose) |
| Dashboard | Streamlit |

## Project structure

```
├── docker-compose.yml        Zookeeper, Kafka, PostgreSQL, and a one-shot job that creates the topic
├── requirements.txt
├── run.py                    runs the whole pipeline and the evaluation
├── db/
│   └── init.sql              creates (or upgrades) the predictions table
├── scripts/
│   ├── orb_run.sh            one-click run in an OrbStack Ubuntu machine
│   └── orb_stop.sh           stops what orb_run.sh started
├── data/
│   └── test.csv              398 hand-labelled test tweets
├── models/
│   └── sentiment_lr/         pretrained MLlib pipeline
├── results/
│   └── predictions.csv       pipeline output
└── src/
    ├── producer.py   streams the test set into Kafka
    ├── consumer.py   Spark job: Kafka → MLlib → PostgreSQL + predictions.csv
    ├── db.py         PostgreSQL connection and insert helpers
    ├── dashboard.py  Streamlit dashboard over PostgreSQL
    ├── evaluate.py   scores predictions.csv against the human labels, with VADER as baseline
    └── train.py      how the MLlib model was trained (reference only, not run)
```

## Test set

`data/test.csv` holds 398 tweets from the hand-labelled test set of [Sentiment140](http://help.sentiment140.com/for-students) (Go, Bhayani & Huang, 2009): 145 positive, 141 negative and 112 neutral. The columns are `label` and `text`.

## Models

| Model | How it labels a tweet |
| --- | --- |
| MLlib | A saved Spark `PipelineModel`. It cleans the text (lower-case, URL and @mention placeholders, repeated letters shortened), then joins three feature groups: TF-IDF of word unigrams and bigrams, TF-IDF of character 3-grams, and the average 100-dimensional Word2Vec vector of the words. A multinomial logistic regression predicts the label. |
| VADER (baseline) | Not used for the pipeline's prediction. The consumer stores a VADER label next to each MLlib label so the dashboard can compare them live, and `evaluate.py` runs it on the same tweets. It computes a compound score in [-1, 1]; a score above 0.1 is positive, below -0.1 is negative, and anything else is neutral. |

The MLlib model was trained on 20,000 Sentiment140 training tweets labelled by Qwen3.6-35B-A3B, and its Word2Vec vectors were pretrained on all 1.6 million Sentiment140 training tweets. Training is not part of the pipeline; `src/train.py` is the training script, included for reference. It cannot run here as is, because the training data and the Word2Vec model are not included. The whole pipeline, cleaning and Word2Vec included, is stored in `models/sentiment_lr`, so the consumer feeds it raw tweet text. It labels 100,000 tweets in about 4 seconds on an Apple M2.

## Requirements

- Docker Desktop
- Python 3.10
- Java 17 or newer (needed by Spark 4)

## Running the pipeline

Start Docker Desktop, then:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

`run.py` starts Kafka, starts the Spark consumer and waits until it is listening, streams the 398 test tweets through Kafka, waits until every prediction is in `results/predictions.csv`, stops the consumer and Kafka, and prints the evaluation. A run takes about 30 seconds. Pass `--keep-kafka` to leave Kafka running afterwards.

To run the steps by hand instead, use one terminal per long-running step: `docker compose up -d` (Kafka and PostgreSQL), then `streamlit run src/dashboard.py`, then `python src/consumer.py` (wait for `Listening on Kafka topic`), then `python src/producer.py`, then `python src/evaluate.py`, and finally `docker compose down` (`docker compose down -v` also deletes the PostgreSQL data).

## Storage and dashboard

The consumer writes every prediction to the `predictions` table in PostgreSQL: the text, the human label, the MLlib label, the VADER label and score, the Spark micro-batch id and a timestamp. Each consumer run gets its own `run_id`. The consumer creates or upgrades the table on start-up (`db/init.sql`). If PostgreSQL is not reachable, it keeps running and writes the CSV only.

`src/dashboard.py` reads the table and refreshes every few seconds while the pipeline runs. It shows:

- messages processed, accuracy and macro-F1 for MLlib and VADER, and how often the two agree
- the latest messages with both predictions
- cumulative accuracy of both models as messages arrive
- both confusion matrices
- throughput: micro-batches, messages per batch, messages per second
- the distribution of VADER compound scores

Start it with `streamlit run src/dashboard.py` and open http://localhost:8501. A sidebar picks the consumer run (the newest by default).

## One-click run (OrbStack)

On a Mac with [OrbStack](https://orbstack.dev) and an Ubuntu machine, run this from the project folder in a Mac terminal:

```bash
orb bash scripts/orb_run.sh
```

It copies the project to `~/review-analysis` in Ubuntu, installs Java 17, PostgreSQL, Kafka (KRaft mode) and the Python packages on the first run, starts the dashboard and the consumer, streams the test set, and prints the evaluation. Logs go to `logs/` in the project folder. Open http://localhost:8501 on the Mac. Stop everything with `orb bash scripts/orb_stop.sh`.

## Results

Results on the 398-tweet test set:

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| VADER (baseline) | 281 / 398 (70.6%) | 0.704 |
| MLlib | 281 / 398 (70.6%) | 0.699 |

Confusion matrices, with the human label in rows and the prediction in columns:

| VADER | positive | negative | neutral |
| --- | --- | --- | --- |
| positive | **115** | 9 | 21 |
| negative | 29 | **88** | 24 |
| neutral | 28 | 6 | **78** |

| MLlib | positive | negative | neutral |
| --- | --- | --- | --- |
| positive | **108** | 24 | 13 |
| negative | 17 | **108** | 16 |
| neutral | 31 | 16 | **65** |

The two models reach the same accuracy but make different mistakes: 62 tweets are labelled correctly only by VADER and 62 only by MLlib. MLlib is better on negative tweets (recall 0.77 against 0.62), and VADER is better on neutral ones (recall 0.70 against 0.58).
