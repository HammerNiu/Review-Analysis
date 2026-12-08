"""
Live dashboard: reads the predictions table in PostgreSQL and refreshes every
few seconds while the pipeline runs.

Usage:
    streamlit run src/dashboard.py      # then open http://localhost:8501
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db  # noqa: E402

LABELS = ["positive", "negative", "neutral"]
LABEL_COLORS = {"positive": "#2e9e5b", "negative": "#d64545", "neutral": "#9aa0a6"}
MODELS = {"VADER": "vader_label", "Qwen3-4B": "qwen_label"}

st.set_page_config(page_title="Real-Time Review Analysis", layout="wide")


@st.cache_resource
def get_engine():
    # Turn the libpq DSN ("host=... port=...") into a SQLAlchemy URL.
    parts = dict(p.split("=", 1) for p in db.PG_DSN.split())
    url = (f"postgresql+psycopg2://{parts.get('user')}:{parts.get('password')}"
           f"@{parts.get('host', 'localhost')}:{parts.get('port', 5432)}/{parts.get('dbname')}")
    return create_engine(url, pool_pre_ping=True)


def query(sql, **params):
    with get_engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def accuracy(df, col):
    labelled = df[df["true_label"].notna()]
    if labelled.empty:
        return None
    return (labelled[col] == labelled["true_label"]).mean()


def macro_f1(df, col):
    labelled = df[df["true_label"].notna()]
    if labelled.empty:
        return None
    f1s = []
    for c in LABELS:
        tp = ((labelled[col] == c) & (labelled["true_label"] == c)).sum()
        pred, true = (labelled[col] == c).sum(), (labelled["true_label"] == c).sum()
        p = tp / pred if pred else 0.0
        r = tp / true if true else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return sum(f1s) / len(f1s)


def fmt(x):
    return "—" if x is None else f"{x:.1%}"


def fmt_f1(x):
    return "—" if x is None else f"{x:.3f}"


# ---------- sidebar ----------
st.title("Real-Time Review Analysis")
st.caption("Kafka → Spark Structured Streaming → VADER + Qwen3-4B → PostgreSQL")

try:
    runs = query("""
        SELECT run_id, min(created_at) AS started, count(*) AS n
        FROM predictions GROUP BY run_id ORDER BY started DESC
    """)
except Exception as e:
    st.error(f"Cannot reach PostgreSQL ({e}). Is `docker compose up -d` running?")
    st.stop()

if runs.empty:
    st.info("No predictions yet. Start the consumer, then the producer.")
    st.stop()

with st.sidebar:
    st.header("Filters")
    run_labels = {r.run_id: f"{r.run_id}  ({r.n} rows)" for r in runs.itertuples()}
    run_id = st.selectbox("Consumer run", list(run_labels), format_func=run_labels.get,
                          help="The newest run is selected by default.")
    source = st.radio("Source", ["all", "sentiment140", "trustpilot"], horizontal=True)
    refresh = st.slider("Refresh every (s)", 1, 30, 3)


@st.fragment(run_every=refresh)
def live_view():
    df = query("SELECT * FROM predictions WHERE run_id = :run ORDER BY id", run=run_id)
    if source != "all":
        df = df[df["source"] == source]
    if df.empty:
        st.info("No rows for this filter yet.")
        return

    # ---------- KPIs ----------
    k = st.columns(5)
    k[0].metric("Messages processed", len(df))
    k[1].metric("VADER accuracy", fmt(accuracy(df, "vader_label")))
    k[2].metric("Qwen accuracy", fmt(accuracy(df, "qwen_label")))
    k[3].metric("VADER macro-F1", fmt_f1(macro_f1(df, "vader_label")))
    k[4].metric("Qwen macro-F1", fmt_f1(macro_f1(df, "qwen_label")))
    missing = df["qwen_label"].isna().sum()
    if missing:
        st.warning(f"{missing} rows have no Qwen label (server down?); they count as wrong.")

    # ---------- live feed + rolling accuracy ----------
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Latest messages")
        feed = df.tail(15).iloc[::-1][
            ["text", "true_label", "vader_label", "qwen_label",
             "source", "brand", "stars", "created_at"]].copy()
        feed["created_at"] = pd.to_datetime(feed["created_at"]).dt.strftime("%H:%M:%S")
        st.dataframe(feed, hide_index=True, width="stretch", height=420)
    with right:
        st.subheader("Cumulative accuracy")
        labelled = df[df["true_label"].notna()].reset_index(drop=True)
        if not labelled.empty:
            curve = pd.DataFrame({
                name: (labelled[c] == labelled["true_label"]).expanding().mean()
                for name, c in MODELS.items()
            })
            curve.index = curve.index + 1
            curve.index.name = "messages"
            st.line_chart(curve, height=420)

    # ---------- confusion matrices ----------
    st.subheader("Confusion matrices (rows = true label, columns = prediction)")
    cols = st.columns(len(MODELS))
    labelled = df[df["true_label"].notna()]
    for c, (name, col) in zip(cols, MODELS.items()):
        cm = pd.crosstab(labelled["true_label"], labelled[col].fillna("none"))
        cm = cm.reindex(index=LABELS, columns=LABELS + ["none"], fill_value=0)
        if cm["none"].sum() == 0:
            cm = cm.drop(columns="none")
        c.markdown(f"**{name}**")
        c.dataframe(cm, width="stretch")

    # ---------- per-brand view (Trustpilot) ----------
    tp = df[df["source"] == "trustpilot"]
    if not tp.empty:
        st.subheader("Trustpilot: predicted sentiment by brand (Qwen)")
        by_brand = (tp.assign(pred=tp["qwen_label"].fillna(tp["vader_label"]))
                      .pivot_table(index="brand", columns="pred", values="id",
                                   aggfunc="count", fill_value=0)
                      .reindex(columns=LABELS, fill_value=0))
        st.bar_chart(by_brand, height=320, color=[LABEL_COLORS[c] for c in by_brand.columns])

        st.subheader("Trustpilot: accuracy by brand")
        rows = []
        for brand, g in tp.groupby("brand"):
            rows.append({"brand": brand, "reviews": len(g),
                         "avg stars": round(g["stars"].mean(), 2),
                         "VADER acc": accuracy(g, "vader_label"),
                         "Qwen acc": accuracy(g, "qwen_label")})
        st.dataframe(pd.DataFrame(rows).style.format({"avg stars": "{:.2f}", "VADER acc": fmt,
                                                      "Qwen acc": fmt}),
                     hide_index=True, width="stretch")

    # ---------- VADER score distribution ----------
    st.subheader("VADER compound score distribution")
    counts = (pd.cut(df["vader_score"], bins=[i / 10 for i in range(-10, 11)], include_lowest=True)
                .value_counts(sort=False))
    hist = pd.DataFrame({"score": [round(iv.left + 0.05, 2) for iv in counts.index],
                         "messages": counts.values})
    st.bar_chart(hist, x="score", y="messages", height=250)


live_view()
