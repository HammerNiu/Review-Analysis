"""
PostgreSQL helpers shared by the consumer (writes) and the dashboard (reads).

Connection settings come from PG_DSN, which defaults to the database started by
docker-compose.yml.
"""
import os
from pathlib import Path

INIT_SQL = Path(__file__).resolve().parents[1] / "db" / "init.sql"

PG_DSN = os.environ.get(
    "PG_DSN", "host=127.0.0.1 port=5432 dbname=reviews user=reviews password=reviews"
)

INSERT_SQL = """
INSERT INTO reviews (run_id, batch_id, category, company, stars, sentiment, title, text)
VALUES (%(run_id)s, %(batch_id)s, %(category)s, %(company)s, %(stars)s, %(sentiment)s,
        %(title)s, %(text)s)
"""


def connect():
    """Return an autocommit connection, or None if Postgres is unreachable."""
    try:
        import psycopg2
        conn = psycopg2.connect(PG_DSN, connect_timeout=3)
        conn.autocommit = True
        with conn.cursor() as cur:  # create the table if needed (idempotent)
            cur.execute(INIT_SQL.read_text())
        return conn
    except Exception as e:
        print(f"[postgres] not connected: {e}")
        return None


def insert_reviews(conn, run_id, batch_id, rows):
    params = [
        {
            "run_id": run_id,
            "batch_id": batch_id,
            "category": r.get("category") or None,
            "company": r.get("company") or None,
            "stars": r.get("stars"),
            "sentiment": r["mllib_label"],
            "title": r.get("title") or None,
            "text": r["text"],
        }
        for r in rows
    ]
    with conn.cursor() as cur:
        cur.executemany(INSERT_SQL, params)
