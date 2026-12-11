# Real-Time Review Monitoring

**Columbia University — EECS E6893: Big Data Analytics**  
**Project team:** Xianghao Zhang · Hammer Niu · Jiajun Sun

Trustpilot reviews → Kafka → Spark Structured Streaming + Spark MLlib → PostgreSQL → Streamlit dashboard

A producer replays historical Trustpilot reviews into Kafka at random intervals to simulate a live review feed. Spark Structured Streaming classifies each review as positive, neutral or negative using a pretrained Spark MLlib sentiment model and stores the results in PostgreSQL. The Streamlit dashboard provides interactive sentiment monitoring, trends, alerts, rankings and complaint analysis. Qwen is used offline to generate training labels, not for streaming inference.

## Architecture

```text
data/trustpilot_reviews.csv         10,000 Trustpilot reviews (src/fetch_reviews.py)
        │  src/producer.py           loops over reviews, Poisson arrivals at --rate per second
        ▼
Kafka topic: sentiment-topic         {"text", "title", "company", "category", "stars", "label"}
        │  src/consumer.py           Spark Structured Streaming, one micro-batch at a time
        ▼
MLlib sentiment model (models/sentiment_lr)
        ▼
PostgreSQL (reviews table) ──▶ src/dashboard.py   Streamlit, http://localhost:8501
results/predictions.csv    ──▶ src/evaluate.py    optional: scores against a reference label
```

| Component | Technology |
| --- | --- |
| Data | Trustpilot reviews from Hugging Face |
| Messaging | Kafka + ZooKeeper (Docker Compose) |
| Stream processing | PySpark 4.2 Structured Streaming |
| Training labels | Qwen3.6-35B-A3B |
| Sentiment model | Spark MLlib pipeline (pretrained) |
| Storage | PostgreSQL 16 (Docker Compose) |
| Dashboard | Streamlit + Altair |

## Project structure

```text
├── .streamlit/
│   └── config.toml            Dashboard theme configuration
├── docker-compose.yml         ZooKeeper, Kafka, PostgreSQL and topic initialization
├── requirements.txt
├── run.py                     Starts the pipeline and streams reviews until Ctrl-C
├── db/
│   └── init.sql               Creates the reviews table
├── data/
│   ├── trustpilot_reviews.csv 10,000 Trustpilot reviews
│   ├── test.csv               398 hand-labelled tweets for model evaluation
│   └── raw/                   Full Hugging Face download (not in git)
├── models/
│   └── sentiment_lr/          Pretrained MLlib pipeline
├── results/
│   └── predictions.csv        Consumer output (not in git)
└── src/
    ├── fetch_reviews.py       Downloads and samples the dataset
    ├── producer.py            Streams reviews into Kafka
    ├── consumer.py            Kafka → MLlib → PostgreSQL + predictions.csv
    ├── db.py                  PostgreSQL connection and insert helpers
    ├── dashboard.py           Redesigned Streamlit review monitor
    ├── dashboard_V1.py        Original dashboard retained for reference
    ├── evaluate.py            Evaluation against reference labels, with VADER baseline
    └── train.py               MLlib training script (reference only)
```

## Data

The reviews come from [Kerassy/trustpilot-reviews-123k](https://huggingface.co/datasets/Kerassy/trustpilot-reviews-123k) on Hugging Face (MIT licence): 123,181 English Trustpilot reviews of 1,680 companies in 22 categories, each with a title, review text and a 1–5 star rating.

`src/fetch_reviews.py` downloads the full file (130 MB) to `data/raw/` and writes a shuffled sample of 10,000 reviews to `data/trustpilot_reviews.csv`, which is included in the repository so the pipeline runs without the download. The sample covers 1,615 companies and all 22 categories; its star ratings are spread fairly evenly (1,938 one-star to 2,494 five-star reviews). Whitespace inside reviews is collapsed to single spaces, so every review is one CSV row. The columns are `category`, `company`, `stars`, `label`, `title` and `text`; `label` is derived from the stars (1–2 negative, 3 neutral, 4–5 positive) and is used as an evaluation reference, not as an input feature for sentiment prediction.

To rebuild the sample, or make a bigger one: `python src/fetch_reviews.py --n 50000`.

## Requirements

- Docker Desktop
- Python 3.10
- Java 17 or newer (needed by Spark 4)

## Running the monitor

Start Docker Desktop, then run from the project root:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

`run.py` starts Kafka and PostgreSQL, starts the dashboard, starts the Spark consumer and waits until it is reading from Kafka, opens http://localhost:8501 in the browser, and then streams reviews without end: about 10 a second, at random intervals, starting again in a new order after the last review. Press Ctrl-C to stop; `run.py` stops the producer, the consumer, the dashboard and the containers. The reviews stay in the PostgreSQL volume.

| Option | Effect |
| --- | --- |
| `--rate 30` | 30 reviews a second on average (default 10) |
| `--limit 1000` | Stream 1,000 reviews once, then keep the dashboard up until Ctrl-C |
| `--no-browser` | Do not open the dashboard in the browser |
| `--keep-containers` | Leave Kafka and PostgreSQL running after Ctrl-C |

To run the steps by hand instead, use one terminal per long-running step:

```bash
docker compose up -d                     # Kafka and PostgreSQL
streamlit run src/dashboard.py           # http://localhost:8501
python src/consumer.py                   # wait for "Listening on Kafka topic"
python src/producer.py --loop --quiet    # Ctrl-C to stop
docker compose down                      # -v also deletes the reviews
```

The consumer reads only messages sent after it starts, so start it before the producer.

## Dashboard

The redesigned Streamlit dashboard reads the PostgreSQL `reviews` table and refreshes every few seconds. It uses a sliding processing-time window (five minutes by default) and compares headline metrics with the preceding window.

| View | Features |
| --- | --- |
| **Overview** | Review counts, reviews per minute, negative share, average rating, active alerts, sentiment trends and distribution, recent reviews |
| **Rankings** | Category rankings by negative share and company rankings by negative review count |
| **Complaints** | Frequent words and two-word phrases in model-negative reviews, with expandable review details |
| **Review feed** | Recent reviews, predicted sentiment, star ratings, expandable text and rating mismatch indicators |

The time-window selector and **Filters & alerts** menu provide category and company filters, alert thresholds, minimum review counts, refresh intervals and pause/resume controls. Alerts default to at least 20 reviews and a negative share of at least 50%.

Rating mismatch compares the model prediction with a star-derived reference (1–2 negative, 3 neutral, 4–5 positive). A mismatch is a signal for inspection, not proof of a classification error.

The dashboard displays a simulated live replay of historical reviews, not live website scraping. The dark theme is configured in `.streamlit/config.toml`. The original dashboard is preserved in `src/dashboard_V1.py`.

## Integration validation

The updated pipeline was tested on commit [`c65f199`](https://github.com/HammerNiu/Review-Analysis/commit/c65f199c6fa247a85e2d789a085e375ce478b976) using a controlled replay.

| Test | Result |
| --- | --- |
| Kafka → Spark → PostgreSQL | All 1,200 replayed reviews persisted, with review content and sentiment labels matching Spark output |
| Dashboard views | All four views rendered successfully |
| Interactive controls | Auto-refresh, pause/resume, time windows, company/category filters, empty results and alert settings passed |
| Rating mismatch | 15 of 25 inspected reviews were correctly flagged under the star-based mismatch rule |

The integration test used standalone Kafka 4.2.1 (KRaft) and PostgreSQL 16.16 containers. The repository's default Confluent/ZooKeeper Docker Compose startup was not revalidated in this test. These results verify integration behavior, not classification accuracy or maximum throughput.

## Storage

The consumer writes every review to the `reviews` table in PostgreSQL: category, company, stars, title, text, the MLlib sentiment, the Spark micro-batch id, the consumer run id, and the time it was processed (`created_at`, which the dashboard's time window uses). The consumer creates the table on start-up (`db/init.sql`). If PostgreSQL is not reachable, it keeps running and writes `results/predictions.csv` only.

## Sentiment model

The MLlib model is a saved Spark `PipelineModel`. It cleans the text (lower-case, URL and @mention placeholders, repeated letters shortened), then joins three feature groups: TF-IDF of word unigrams and bigrams, TF-IDF of character 3-grams, and the average 100-dimensional Word2Vec vector of the words. A multinomial logistic regression predicts positive, neutral or negative. The whole pipeline is stored in `models/sentiment_lr`, so the consumer feeds it raw text.

The model was trained on tweets, not reviews: approximately 20,000 Sentiment140 training tweets labelled by Qwen3.6-35B-A3B, with Word2Vec vectors pretrained on all 1.6 million Sentiment140 training tweets. `src/train.py` is the training script, included for reference. It cannot run here as is, because the training data and the Word2Vec model are not included.

### On tweets

Results on the 398-tweet Sentiment140 test set. To reproduce them, start the containers and the consumer as in the manual steps above, then run `python src/producer.py --csv data/test.csv --rate 50` and, once the consumer has printed every batch, `python src/evaluate.py`.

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

### On reviews

On Trustpilot reviews the model leans negative. Scored against the star rating on 1,398 streamed reviews (`python src/evaluate.py` after a run), it reaches 60.4% agreement and a macro-F1 of 0.486. It flags most 1–2 star reviews as negative (85%), but also 45% of 4-star and 24% of 5-star reviews, and it rarely predicts neutral. The dashboard's negative share therefore runs higher than the star ratings suggest (about 58% against 36% one- and two-star reviews). Star-derived labels are an imperfect proxy for text sentiment, and training on tweets rather than customer reviews introduces domain shift.
