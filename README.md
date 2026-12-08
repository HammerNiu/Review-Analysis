# Real-Time Review Analysis

Kafka → Spark Structured Streaming → VADER + Qwen → predictions CSV

 A producer streams labelled tweets into Kafka. A Spark Structured Streaming job labels each tweet with two sentiment models, a lexicon baseline (VADER) and a zero-shot LLM (Qwen3-4B-Instruct). An evaluation script then scores both models against the human labels.

## Architecture

```
data/sentiment140_sample.csv
        │  src/producer.py         {"text": ..., "label": ...}
        ▼
Kafka topic: sentiment-topic
        │  src/consumer.py         Spark Structured Streaming
        ▼
  VADER UDF  +  Qwen UDF ──HTTP──▶ mlx_lm.server (localhost:8080)
        ▼
results/predictions.csv
        │  src/evaluate.py
        ▼
accuracy · per-class F1 · confusion matrices
```

| Component | Technology |
| --- | --- |
| Messaging | Kafka + Zookeeper (Docker Compose) |
| Stream processing | PySpark 4.2 Structured Streaming |
| Baseline model | VADER |
| LLM model | Qwen3-4B-Instruct-2507 (4-bit), served locally by MLX |

## Project structure

```
├── docker-compose.yml        Zookeeper, Kafka, and a one-shot job that creates the topic
├── requirements.txt
├── data/
│   └── sentiment140_sample.csv   100 labelled tweets (test set)
├── results/
│   └── predictions.csv           pipeline output
└── src/
    ├── producer.py   streams the test set into Kafka
    ├── consumer.py   Spark job: Kafka → VADER + Qwen → predictions.csv
    ├── models.py     VADER and Qwen labelling functions
    └── evaluate.py   scores predictions.csv against the human labels
```

## Test set

`data/sentiment140_sample.csv` contains 100 tweets sampled from the hand-labelled test set of [Sentiment140](http://help.sentiment140.com/for-students) (Go, Bhayani & Huang, 2009). The sample was drawn with seed 42, in proportion to class size: 37 positive, 35 negative and 28 neutral. The columns are `label` and `text`.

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

Run each long-running step in its own terminal, with the virtual environment activated.

**1. Install the dependencies**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Start Kafka**

```bash
docker compose up -d
```

The `kafka-init` container creates the `sentiment-topic` topic and exits.

**3. Start the Qwen server**

```bash
mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit --port 8080
```

The first run downloads about 2.3 GB into `~/.cache/huggingface`.

**4. Start the Spark consumer**

```bash
python src/consumer.py
```

Wait for the `Listening on Kafka topic` message. The consumer reads only new messages, so it must be running before the producer starts. Each run overwrites `results/predictions.csv`.

**5. Stream the test set**

```bash
python src/producer.py --delay 0.1
```

Leave out `--delay` to send one tweet per second. The consumer prints each label as it arrives. Once all 100 rows are in `results/predictions.csv`, stop the consumer with Ctrl-C.

**6. Evaluate**

```bash
python src/evaluate.py
```

**7. Clean up**

```bash
docker compose down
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
