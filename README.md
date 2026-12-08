# Real-Time Review Analysis

Trustpilot / Sentiment140 → Kafka → Spark Structured Streaming → VADER + Qwen → PostgreSQL → Streamlit dashboard

A producer streams labelled tweets (Sentiment140) or scraped Trustpilot reviews into Kafka. A Spark Structured Streaming job labels each tweet with two sentiment models, a lexicon baseline (VADER) and a zero-shot LLM (Qwen3-4B-Instruct). Results go to PostgreSQL and a CSV. A Streamlit dashboard shows them live, and an evaluation script scores both models against the human labels (or, for Trustpilot, labels derived from the star rating).

## Architecture

```
data/sentiment140_sample.csv      Trustpilot ──src/scraper.py──▶ data/trustpilot_reviews.csv
        │                                                            │
        └──────────── src/producer.py ◀──────────────────────────────┘
        │   {"text", "label", "source", "brand", "stars"}
        ▼
Kafka topic: sentiment-topic
        │  src/consumer.py         Spark Structured Streaming
        ▼
  VADER UDF  +  Qwen UDF ──HTTP──▶ mlx_lm.server (localhost:8080)
        ▼
PostgreSQL (predictions table) ──▶ src/dashboard.py (Streamlit, localhost:8501)
results/predictions.csv        ──▶ src/evaluate.py: accuracy · per-class F1 · confusion matrices
```

| Component | Technology |
| --- | --- |
| Messaging | Kafka + Zookeeper (Docker Compose) |
| Stream processing | PySpark 4.2 Structured Streaming |
| Baseline model | VADER |
| LLM model | Qwen3-4B-Instruct-2507 (4-bit), served locally by MLX |
| Data collection | requests + BeautifulSoup (Trustpilot) |
| Storage | PostgreSQL 16 (Docker Compose) |
| Dashboard | Streamlit |

## Project structure

```
├── docker-compose.yml        Zookeeper, Kafka, PostgreSQL, and a one-shot job that creates the topic
├── requirements.txt
├── db/
│   └── init.sql                  creates the predictions table
├── data/
│   ├── sentiment140_sample.csv   100 labelled tweets (test set)
│   └── trustpilot_reviews.csv    scraped reviews (written by src/scraper.py)
├── results/
│   └── predictions.csv           pipeline output
└── src/
    ├── scraper.py    scrapes Trustpilot reviews, labels them from the star rating
    ├── producer.py   streams a labelled CSV into Kafka
    ├── consumer.py   Spark job: Kafka → VADER + Qwen → PostgreSQL + predictions.csv
    ├── db.py         PostgreSQL connection and insert helpers
    ├── dashboard.py  Streamlit dashboard over PostgreSQL
    ├── models.py     VADER and Qwen labelling functions
    └── evaluate.py   scores predictions.csv against the human labels
```

## Test set

`data/sentiment140_sample.csv` contains 100 tweets sampled from the hand-labelled test set of [Sentiment140](http://help.sentiment140.com/for-students) (Go, Bhayani & Huang, 2009). The sample was drawn with seed 42, in proportion to class size: 37 positive, 35 negative and 28 neutral. The columns are `label` and `text`.

## Trustpilot reviews

**Default source:** Trustpilot's bot protection answers scripted requests with HTTP 403, so `src/fetch_reviews.py` builds `data/trustpilot_reviews.csv` from the public [Trustpilot Reviews 123k](https://huggingface.co/datasets/Kerassy/trustpilot-reviews-123k) dataset (MIT licence; 123,181 Trustpilot UK reviews of 1,680 companies, collected Dec 2024 – Jan 2025). It keeps the 6 companies with the most reviews and samples up to 30 reviews per label (seed 42). The live scraper below is kept for reference.


`src/scraper.py` collects public reviews from `trustpilot.com/review/<company domain>` (by default Starbucks, McDonald's, Nike, Adidas, Uber and Amazon, 2 pages each). It reads the JSON that Trustpilot embeds in each page and falls back to the rendered review cards. Reviews carry no sentiment label, so the star rating serves as a weak label: 1–2 stars are negative, 3 is neutral and 4–5 are positive. This gives a second, out-of-domain test set (product reviews instead of tweets). Star ratings are skewed towards 1 and 5, so `--balance N` keeps at most N reviews per label.

Keep requests few and slow (the default delay is 3 s), and check Trustpilot's terms of use before scraping. Commit the CSV so demos do not depend on the live site.

## Models

`src/models.py` defines both models, and `src/consumer.py` applies them as Spark UDFs.

| Model | How it labels a tweet |
| --- | --- |
| VADER (baseline) | Computes a compound score in [-1, 1]. A score above 0.1 is positive, below -0.1 is negative, and anything else is neutral. |
| Qwen3-4B-Instruct (zero-shot) | Gets a system prompt asking for exactly one word (positive, negative or neutral), at temperature 0. It is called over the OpenAI-compatible API of `mlx_lm.server`. |

If the Qwen server cannot be reached, `qwen_label` is left empty and the stream keeps running.

## Requirements

- Docker Desktop
- Python 3.10
- Java 17 or newer (needed by Spark 4)
- A Mac with Apple Silicon (M1 or newer) for the Qwen model, because MLX only runs there

## Running the pipeline

### One-click run (OrbStack Ubuntu machine + Qwen on the Mac)

1. On the Mac, in a terminal in this folder: `bash scripts/start_qwen_mac.sh` (leave it open).
2. In a second Mac terminal, in this folder: `orb bash scripts/orb_run.sh` (`orb` runs the command in your default OrbStack Linux machine, in the same folder).

`orb_run.sh` copies the project to `~/review-analysis`, installs Java 17, PostgreSQL, Kafka (KRaft) and the Python packages on the first run, starts the dashboard and the consumer, streams both datasets, and prints the scores. Logs go to `logs/` in this folder. Open http://localhost:8501 on the Mac. Stop with `orb bash scripts/orb_stop.sh`.

Requirements: an Apple Silicon Mac (for MLX) and [OrbStack](https://orbstack.dev) with an Ubuntu machine. Without OrbStack, use the manual Docker Compose steps below.

### Manual run (Docker Compose on the Mac)

Run each long-running step in its own terminal, with the virtual environment activated.

**1. Install the dependencies**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Start Kafka and PostgreSQL**

```bash
docker compose up -d
```

The `kafka-init` container creates the `sentiment-topic` topic and exits. The `postgres` container creates the `predictions` table on first start.

**3. Start the Qwen server**

```bash
mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8080
```

The first run downloads about 2.3 GB into `~/.cache/huggingface`.

**3b. (Optional) Scrape Trustpilot reviews**

```bash
python src/scraper.py --pages 2 --balance 30
```

**3c. Start the dashboard**

```bash
streamlit run src/dashboard.py
```

Open http://localhost:8501. It refreshes every few seconds and shows the newest consumer run by default.

**4. Start the Spark consumer**

```bash
python src/consumer.py
```

Wait for the `Listening on Kafka topic` message. The consumer reads only new messages, so it must be running before the producer starts. Each run overwrites `results/predictions.csv`.

**5. Stream the test set**

```bash
python src/producer.py --delay 0.1
```

To stream the Trustpilot reviews instead, run `python src/producer.py --csv data/trustpilot_reviews.csv --delay 0.1`. Leave out `--delay` to send one message per second. The consumer prints each label as it arrives. Once all 100 rows are in `results/predictions.csv`, stop the consumer with Ctrl-C.

**6. Evaluate**

```bash
python src/evaluate.py
python src/evaluate.py --source trustpilot   # score only one source
```

**7. Clean up**

```bash
docker compose down        # keeps the PostgreSQL data
docker compose down -v     # also deletes it
```

## Results

Results on the 100-tweet test set:

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| VADER (baseline) | 76 / 100 | 0.754 |
| Qwen3-4B-Instruct zero-shot | **81 / 100** | **0.807** |

Confusion matrices, with the human label in rows and the prediction in columns:

| VADER | positive | negative | neutral |
| --- | --- | --- | --- |
| positive | **32** | 2 | 3 |
| negative | 6 | **21** | 8 |
| neutral | 3 | 2 | **23** |

| Qwen | positive | negative | neutral |
| --- | --- | --- | --- |
| positive | **30** | 1 | 6 |
| negative | 3 | **29** | 3 |
| neutral | 4 | 2 | **22** |

Most of Qwen's gain comes from negative tweets, where its recall rises from 0.60 to 0.83. Sarcasm and slang mislead VADER's word lexicon on these tweets. Qwen takes about 0.4 s per tweet on an Apple M2, while VADER is near-instant.
