"""
Run the whole pipeline with one command:
start Kafka and PostgreSQL -> start the Spark consumer -> stream the test set -> wait for all
predictions -> evaluate (MLlib vs VADER baseline) -> stop everything.

Usage:
    python run.py                 # Docker Desktop must be running
    python run.py --keep-kafka    # leave Kafka and PostgreSQL running afterwards
"""
import argparse
import csv
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEST_CSV = ROOT / "data" / "test.csv"
OUT_CSV = ROOT / "results" / "predictions.csv"


def step(msg):
    print(f"\n==> {msg}", flush=True)


def wait_for(condition, timeout, what):
    deadline = time.time() + timeout
    while not condition():
        if time.time() > deadline:
            raise SystemExit(f"Timed out after {timeout}s waiting for {what}.")
        time.sleep(1)


def compose(*args, capture=False):
    result = subprocess.run(["docker", "compose", *args], cwd=ROOT,
                            capture_output=capture, text=True)
    if result.returncode != 0:
        raise SystemExit(f"docker compose {' '.join(args)} failed (is Docker Desktop running?)\n"
                         f"{result.stderr or ''}")
    return result


def count_rows(path):
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return max(sum(1 for _ in f) - 1, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=0.01, help="seconds between tweets")
    parser.add_argument("--keep-kafka", action="store_true", help="don't stop Kafka and PostgreSQL at the end")
    args = parser.parse_args()

    with open(TEST_CSV, newline="", encoding="utf-8") as f:
        n_tweets = sum(1 for _ in csv.DictReader(f))

    consumer = None
    try:
        step("Starting Kafka")
        compose("up", "-d", capture=True)
        wait_for(lambda: compose("ps", "-a", "kafka-init", "--format", "{{.State}}",
                                 capture=True).stdout.strip() == "exited", 120, "the Kafka topic")

        step("Starting the Spark consumer")
        consumer = subprocess.Popen([sys.executable, "src/consumer.py"], cwd=ROOT,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ready = threading.Event()

        def relay():  # show the consumer's own output, without Spark's log noise
            for line in consumer.stdout:
                if line.startswith(("true=", "...", "Listening", "Traceback", "[postgres]")) or "Error" in line:
                    print("   " + line, end="", flush=True)
                if line.startswith("Listening"):
                    ready.set()

        threading.Thread(target=relay, daemon=True).start()
        wait_for(lambda: ready.is_set() or consumer.poll() is not None, 180, "the consumer")
        if consumer.poll() is not None:
            raise SystemExit("The consumer exited before it was ready; see its output above.")

        step(f"Streaming {n_tweets} test tweets into Kafka")
        producer = subprocess.Popen([sys.executable, "src/producer.py", "--delay", str(args.delay)],
                                    cwd=ROOT, stdout=subprocess.DEVNULL)
        wait_for(lambda: producer.poll() is not None or consumer.poll() is not None,
                 n_tweets * args.delay + 120, "the producer")
        if producer.poll() is None:  # the consumer died first
            producer.terminate()
            producer.wait()
        elif producer.returncode != 0:
            raise SystemExit(f"The producer failed (exit code {producer.returncode}).")
        wait_for(lambda: count_rows(OUT_CSV) >= n_tweets or consumer.poll() is not None,
                 300, "all predictions")
        if count_rows(OUT_CSV) < n_tweets:
            raise SystemExit(f"The consumer exited after {count_rows(OUT_CSV)} of {n_tweets} "
                             "predictions; see its output above.")
        print(f"   {count_rows(OUT_CSV)} predictions written to {OUT_CSV.relative_to(ROOT)}")
    finally:
        if consumer and consumer.poll() is None:
            consumer.terminate()
            try:
                consumer.wait(timeout=30)
            except subprocess.TimeoutExpired:
                consumer.kill()
        if not args.keep_kafka:
            step("Stopping Kafka")
            compose("down", capture=True)

    step("Evaluating")
    subprocess.run([sys.executable, "src/evaluate.py"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
