"""
PostgreSQL helpers shared by the consumer (writes) and the dashboard (reads).

Connection settings come from PG_DSN, which defaults to the database started by
docker-compose.yml.
"""
import os

PG_DSN = os.environ.get(
    "PG_DSN", "host=localhost port=5432 dbname=reviews user=reviews password=reviews"
)

INSERT_SQL = """
INSERT INTO predictions
    (run_id, source, brand, stars, true_label, vader_label, vader_score, qwen_label, text)
VALUES
    (%(run_id)s, %(source)s, %(brand)s, %(stars)s, %(true_label)s,
     %(vader_label)s, %(vader_score)s, %(qwen_label)s, %(text)s)
"""


def connect():
    """Return an autocommit connection, or None if Postgres is unreachable."""
    try:
        import psycopg2
        conn = psycopg2.connect(PG_DSN, connect_timeout=3)
        conn.autocommit = True
        return conn
    except Exception as e:
        print(f"[postgres] not connected: {e}")
        return None


def insert_predictions(conn, run_id, rows):
    params = [
        {
            "run_id": run_id,
            "source": r.get("source") or "sentiment140",
            "brand": r.get("brand") or None,
            "stars": r.get("stars"),
            "true_label": r.get("true_label") or None,
            "vader_label": r.get("vader_label"),
            "vader_score": r.get("vader_score"),
            "qwen_label": r.get("qwen_label"),
            "text": r.get("text"),
        }
        for r in rows
    ]
    with conn.cursor() as cur:
        cur.executemany(INSERT_SQL, params)
