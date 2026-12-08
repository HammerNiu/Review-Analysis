"""
Sentiment models used by the pipeline.

- VADER  (baseline): lexicon/rule-based, runs in-process.
- Qwen   (zero-shot LLM): Qwen3-4B-Instruct served locally by `mlx_lm.server`
  (OpenAI-compatible HTTP API), asked to answer with a single label.

The Spark consumer wraps these functions as UDFs.
"""
import json
import os
import urllib.request

LABELS = ("positive", "negative", "neutral")

# ---------- VADER (baseline) ----------
VADER_THRESHOLD = 0.1
_vader = None


def _get_vader():
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
    return _vader


def vader_score(text):
    """VADER compound score in [-1, 1]."""
    if text is None:
        return 0.0
    return float(_get_vader().polarity_scores(text)["compound"])


def vader_label(text):
    if text is None:
        return None
    c = vader_score(text)
    if c > VADER_THRESHOLD:
        return "positive"
    if c < -VADER_THRESHOLD:
        return "negative"
    return "neutral"


# ---------- Qwen (zero-shot) ----------
QWEN_URL = os.environ.get("QWEN_URL", "http://127.0.0.1:8080/v1/chat/completions")
QWEN_TIMEOUT = float(os.environ.get("QWEN_TIMEOUT", "30"))

QWEN_SYSTEM_PROMPT = (
    "You are a sentiment classifier for tweets. "
    "Classify the overall sentiment of the tweet as positive, negative, or neutral. "
    "Use neutral for factual statements or tweets with no clear sentiment. "
    "Reply with exactly one word: positive, negative, or neutral."
)


def parse_label(reply):
    """Map the model's free-text reply to one of LABELS, or None if unrecognised."""
    if not reply:
        return None
    word = reply.strip().lower().split()[0].strip(".,!:;\"'*") if reply.strip() else ""
    for label in LABELS:
        if word.startswith(label):
            return label
    return None


def qwen_label(text):
    """Zero-shot label from the local Qwen server. Returns None if the server is
    unreachable or the reply can't be parsed, so the stream keeps running."""
    if text is None:
        return None
    payload = {
        "messages": [
            {"role": "system", "content": QWEN_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0.0,
        "max_tokens": 5,
    }
    req = urllib.request.Request(
        QWEN_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=QWEN_TIMEOUT) as resp:
            body = json.load(resp)
        return parse_label(body["choices"][0]["message"]["content"])
    except Exception as e:  # server down, timeout, bad response
        print(f"[qwen_label] failed: {e}")
        return None
