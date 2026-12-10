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
INSERT INTO predictions
    (run_id, batch_id, source, brand, stars, true_label, mllib_label,
     vader_label, vader_score, text)
VALUES
    (%(run_id)s, %(batch_id)s, %(source)s, %(brand)s, %(stars)s, %(true_label)s,
     %(mllib_label)s, %(vader_label)s, %(vader_score)s, %(text)s)
"""


def connect():
    """Return an autocommit connection, or None if Postgres is unreachable."""
    try:
        import psycopg2
        conn = psycopg2.connect(PG_DSN, connect_timeout=3)
        conn.autocommit = True
        with conn.cursor() as cur:  # create or upgrade the table (idempotent)
            cur.execute(INIT_SQL.read_text())
        return conn
    except Exception as e:
        print(f"[postgres] not connected: {e}")
        return None


def insert_predictions(conn, run_id, batch_id, rows):
    params = [
        {
            "run_id": run_id,
            "batch_id": batch_id,
            "source": r.get("source") or "sentiment140",
            "brand": r.get("brand") or None,
            "stars": r.get("stars"),
            "true_label": r.get("true_label") or None,
            "mllib_label": r.get("mllib_label"),
            "vader_label": r.get("vader_label"),
            "vader_score": r.get("vader_score"),
            "text": r.get("text"),
        }
        for r in rows
    ]
    with conn.cursor() as cur:
        cur.executemany(INSERT_SQL, params)
