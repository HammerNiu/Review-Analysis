"""
Start the real-time review monitor with one command:
start Kafka and PostgreSQL -> start the dashboard -> start the Spark consumer ->
stream Trustpilot reviews into Kafka without end (the producer loops over the
sample, at random intervals around --rate) -> stop everything on Ctrl-C.

Usage:
    python run.py                     # Docker Desktop must be running; Ctrl-C to stop
    python run.py --rate 50           # 50 reviews per second on average
    python run.py --limit 1000        # stream 1,000 reviews once, then keep the dashboard up
    python run.py --keep-containers   # leave Kafka and PostgreSQL running afterwards
"""
import argparse
import csv
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVIEWS_CSV = ROOT / "data" / "trustpilot_reviews.csv"
OUT_CSV = ROOT / "results" / "predictions.csv"
DASHBOARD_URL = "http://localhost:8501"
stopping = threading.Event()  # set once shutdown starts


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
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)


def stop(proc, name):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            print(f"   {name} did not stop; killing it")
            proc.kill()


def on_sigterm(signum, frame):
    raise KeyboardInterrupt  # shut down the same way as on Ctrl-C


def main():
    signal.signal(signal.SIGTERM, on_sigterm)
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=10.0, help="average reviews per second")
    parser.add_argument("--limit", type=int, default=None,
                        help="stream this many reviews once instead of streaming without end")
    parser.add_argument("--no-browser", action="store_true", help="don't open the dashboard")
    parser.add_argument("--keep-containers", action="store_true",
                        help="don't stop Kafka and PostgreSQL at the end")
    args = parser.parse_args()

    if not REVIEWS_CSV.exists():
        raise SystemExit(f"No reviews at {REVIEWS_CSV}. Run: python src/fetch_reviews.py")
    with open(REVIEWS_CSV, newline="", encoding="utf-8") as f:
        n_reviews = sum(1 for _ in csv.DictReader(f))
    if args.limit:
        n_reviews = min(n_reviews, args.limit)

    consumer = dashboard = producer = None
    try:
        step("Starting Kafka and PostgreSQL")
        compose("up", "-d", capture=True)
        wait_for(lambda: compose("ps", "-a", "kafka-init", "--format", "{{.State}}",
                                 capture=True).stdout.strip() == "exited", 120, "the Kafka topic")

        step(f"Starting the dashboard at {DASHBOARD_URL}")
        dashboard = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "src/dashboard.py",
             "--server.headless", "true", "--server.port", "8501"],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        step("Starting the Spark consumer")
        consumer = subprocess.Popen([sys.executable, "src/consumer.py"], cwd=ROOT,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ready = threading.Event()

        def relay():  # show the consumer's own output, without Spark's log noise
            for line in consumer.stdout:
                if stopping.is_set():
                    continue  # Spark prints stack traces while it is being shut down
                if line.startswith(("...", "Listening", "Traceback", "[postgres]")) or "Error" in line:
                    print("   " + line, end="", flush=True)
                if line.startswith("Listening"):
                    ready.set()

        threading.Thread(target=relay, daemon=True).start()
        wait_for(lambda: ready.is_set() or consumer.poll() is not None, 180, "the consumer")
        if consumer.poll() is not None:
            raise SystemExit("The consumer exited before it was ready; see its output above.")
        if not args.no_browser:
            webbrowser.open(DASHBOARD_URL)

        cmd = [sys.executable, "src/producer.py", "--rate", str(args.rate), "--quiet"]
        if not args.limit:
            step(f"Streaming reviews at about {args.rate:g}/s, without end. "
                 f"Dashboard: {DASHBOARD_URL}. Press Ctrl-C to stop.")
            producer = subprocess.Popen(cmd + ["--loop"], cwd=ROOT, stdout=subprocess.DEVNULL)
            while all(p.poll() is None for p in (producer, consumer, dashboard)):
                time.sleep(1)
            for p, name in ((producer, "producer"), (consumer, "consumer"),
                            (dashboard, "dashboard")):
                if p.poll() is not None:
                    raise SystemExit(f"The {name} stopped (exit code {p.returncode}).")

        secs = n_reviews / args.rate
        took = f"{secs:.0f} s" if secs < 120 else f"{secs / 60:.0f} min"
        step(f"Streaming {n_reviews:,} reviews at about {args.rate:g}/s (about {took}). "
             "Press Ctrl-C to stop.")
        producer = subprocess.Popen(cmd + ["--limit", str(n_reviews)], cwd=ROOT,
                                    stdout=subprocess.DEVNULL)
        wait_for(lambda: producer.poll() is not None or consumer.poll() is not None,
                 n_reviews / args.rate * 1.5 + 120, "the producer")
        if consumer.poll() is not None:
            raise SystemExit("The consumer stopped; see its output above.")
        if producer.returncode != 0:
            raise SystemExit(f"The producer failed (exit code {producer.returncode}).")
        wait_for(lambda: count_rows(OUT_CSV) >= n_reviews or consumer.poll() is not None,
                 120, "the last reviews")

        step(f"All {count_rows(OUT_CSV):,} reviews processed. The dashboard stays up at "
             f"{DASHBOARD_URL}; press Ctrl-C to stop.")
        while consumer.poll() is None and dashboard.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stopping.set()
        stop(producer, "producer")
        stop(consumer, "consumer")
        stop(dashboard, "dashboard")
        if not args.keep_containers:
            step("Stopping Kafka and PostgreSQL (the reviews stay in the database volume)")
            compose("down", capture=True)


if __name__ == "__main__":
    main()
