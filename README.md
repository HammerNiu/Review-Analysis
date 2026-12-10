# Real-Time Review Monitoring

Trustpilot reviews → Kafka → Spark Structured Streaming + Spark MLlib → PostgreSQL → Streamlit dashboard

A producer streams Trustpilot reviews into Kafka without end, at random intervals, the way a live review feed arrives. A Spark Structured Streaming job labels each review as positive, neutral or negative with a pretrained Spark MLlib sentiment model and stores it in PostgreSQL. A Streamlit dashboard watches the stream: review volume, the share of negative reviews over time, alerts for categories and companies whose negative share crosses a threshold, and what the negative reviews are about.

## Architecture

```
data/trustpilot_reviews.csv         10,000 Trustpilot reviews (src/fetch_reviews.py)
        │  src/producer.py           loops over the reviews, Poisson arrivals at --rate per second
        ▼
Kafka topic: sentiment-topic         {"text", "title", "company", "category", "stars", "label"}
        │  src/consumer.py           Spark Structured Streaming, one micro-batch at a time
        ▼
MLlib sentiment model (models/sentiment_lr)
        ▼
PostgreSQL (reviews table) ──▶ src/dashboard.py   Streamlit, http://localhost:8501
results/predictions.csv    ──▶ src/evaluate.py    optional: scores the model against a reference label
```

| Component | Technology |
| --- | --- |
| Data | Trustpilot reviews from Hugging Face |
| Messaging | Kafka + Zookeeper (Docker Compose) |
| Stream processing | PySpark 4.2 Structured Streaming |
| Sentiment model | Spark MLlib pipeline (pretrained) |
| Storage | PostgreSQL 16 (Docker Compose) |
| Dashboard | Streamlit + Altair |

## Project structure

```
├── docker-compose.yml        Zookeeper, Kafka, PostgreSQL, and a one-shot job that creates the topic
├── requirements.txt
├── run.py                    starts everything and streams reviews until Ctrl-C
├── db/
│   └── init.sql              creates the reviews table
├── data/
│   ├── trustpilot_reviews.csv  10,000 Trustpilot reviews, the stream's input
│   ├── test.csv                398 hand-labelled tweets, for evaluating the model
│   └── raw/                    full Hugging Face download (not in git)
├── models/
│   └── sentiment_lr/         pretrained MLlib pipeline
├── results/
│   └── predictions.csv       consumer output (not in git)
└── src/
    ├── fetch_reviews.py  downloads the dataset and writes data/trustpilot_reviews.csv
    ├── producer.py       streams reviews into Kafka
    ├── consumer.py       Spark job: Kafka → MLlib → PostgreSQL + predictions.csv
    ├── db.py             PostgreSQL connection and insert helpers
    ├── dashboard.py      Streamlit review monitor over PostgreSQL
    ├── evaluate.py       scores predictions.csv against reference labels, with VADER as baseline
    └── train.py          how the MLlib model was trained (reference only, not run)
```

## Data

The reviews come from [Kerassy/trustpilot-reviews-123k](https://huggingface.co/datasets/Kerassy/trustpilot-reviews-123k) on Hugging Face (MIT licence): 123,181 English Trustpilot reviews of 1,680 companies in 22 categories, each with a title, the review text and a 1–5 star rating.

`src/fetch_reviews.py` downloads the full file (130 MB) to `data/raw/` and writes a shuffled sample of 10,000 reviews to `data/trustpilot_reviews.csv`, which is in the repository so the pipeline runs without the download. The sample covers 1,615 companies and all 22 categories; its star ratings are spread fairly evenly (1,938 one-star to 2,494 five-star reviews). Whitespace inside reviews is collapsed to single spaces, so every review is one CSV row. The columns are `category`, `company`, `stars`, `label`, `title` and `text`; `label` is derived from the stars (1–2 negative, 3 neutral, 4–5 positive) and is used only by `src/evaluate.py`.

To rebuild the sample, or make a bigger one: `python src/fetch_reviews.py --n 50000`.

## Requirements

- Docker Desktop
- Python 3.10
- Java 17 or newer (needed by Spark 4)

## Running the monitor

Start Docker Desktop, then:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

`run.py` starts Kafka and PostgreSQL, starts the dashboard, starts the Spark consumer and waits until it is reading from Kafka, opens http://localhost:8501 in the browser, and then streams reviews without end: about 10 a second, at random intervals, starting again in a new order after the last review. Press Ctrl-C to stop; `run.py` stops the producer, the consumer, the dashboard and the containers. The reviews stay in the PostgreSQL volume.

| Option | Effect |
| --- | --- |
| `--rate 30` | 30 reviews a second on average (default 10) |
| `--limit 1000` | stream 1,000 reviews once, then keep the dashboard up until Ctrl-C |
| `--no-browser` | don't open the dashboard in the browser |
| `--keep-containers` | leave Kafka and PostgreSQL running after Ctrl-C |

To run the steps by hand instead, use one terminal per long-running step:

```bash
docker compose up -d                     # Kafka and PostgreSQL
streamlit run src/dashboard.py           # http://localhost:8501
python src/consumer.py                   # wait for "Listening on Kafka topic"
python src/producer.py --loop --quiet    # Ctrl-C to stop
docker compose down                      # docker compose down -v also deletes the reviews
```

The consumer reads only messages sent after it starts, so start it before the producer.

## Dashboard

`src/dashboard.py` reads the `reviews` table and refreshes every few seconds. Everything is computed over a sliding time window (the last 5 minutes by default), and the changes shown next to the numbers compare it with the window before.

- **Headline numbers**: reviews in the window, reviews in the last minute, negative share, average stars, and the number of active alerts.
- **Alerts**: every category, and every company, with at least 20 reviews in the window whose negative share is at or above the threshold (50% by default).
- **Review volume by sentiment**: reviews per time bucket, split into positive, neutral and negative.
- **Negative share over time**, against the alert threshold.
- **Categories**: reviews, negative reviews, negative share and average stars per category.
- **Companies with the most negative reviews.**
- **What negative reviews mention**: the most frequent words and two-word phrases in the window's negative reviews.
- **Latest negative reviews**, with company, category and star rating, and a **live feed** of all reviews.

The sidebar sets the time window, filters by category or company name, and sets the alert threshold, the minimum number of reviews before alerting and the refresh interval.

## Storage

The consumer writes every review to the `reviews` table in PostgreSQL: category, company, stars, title, text, the MLlib sentiment, the Spark micro-batch id, the consumer run id, and the time it was processed (`created_at`, which the dashboard's time window uses). The consumer creates the table on start-up (`db/init.sql`). If PostgreSQL is not reachable, it keeps running and writes `results/predictions.csv` only.

## Sentiment model

The MLlib model is a saved Spark `PipelineModel`. It cleans the text (lower-case, URL and @mention placeholders, repeated letters shortened), then joins three feature groups: TF-IDF of word unigrams and bigrams, TF-IDF of character 3-grams, and the average 100-dimensional Word2Vec vector of the words. A multinomial logistic regression predicts positive, neutral or negative. The whole pipeline is stored in `models/sentiment_lr`, so the consumer feeds it raw text.

The model was trained on tweets, not reviews: 20,000 Sentiment140 training tweets labelled by Qwen3.6-35B-A3B, with Word2Vec vectors pretrained on all 1.6 million Sentiment140 training tweets. `src/train.py` is the training script, included for reference. It cannot run here as is, because the training data and the Word2Vec model are not included.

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

On Trustpilot reviews the model leans negative. Scored against the star rating on 1,398 streamed reviews (`python src/evaluate.py` after a run), it reaches 60.4% accuracy and a macro-F1 of 0.486. It flags most 1–2 star reviews as negative (85%), but also 45% of 4-star and 24% of 5-star reviews, and it rarely predicts neutral. The dashboard's negative share therefore runs higher than the star ratings suggest (about 58% against 36% one- and two-star reviews), and alerts fire more often than they would with a model trained on reviews.
