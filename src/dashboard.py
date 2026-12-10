"""
Real-time review monitor: reads the reviews table in PostgreSQL, which the Spark
consumer fills as reviews stream in, and refreshes every few seconds.

It shows review volume and sentiment over a sliding time window, raises alerts
for categories and companies whose share of negative reviews crosses a
threshold, and lists what the negative reviews are about.

Usage:
    streamlit run src/dashboard.py      # then open http://localhost:8501
"""
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db  # noqa: E402

SENTIMENTS = ["positive", "neutral", "negative"]
COLORS = {"positive": "#2e9e5b", "neutral": "#9aa0a6", "negative": "#d64545"}
WINDOWS = {"Last 1 minute": 60, "Last 5 minutes": 300, "Last 15 minutes": 900,
           "Last hour": 3600, "Last 24 hours": 86400, "All time": None}
BUCKETS = [5, 10, 30, 60, 300, 900, 3600]  # seconds; picked so a chart has ~30 bars

STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before
being below between both but by can could did do does doing down during each even ever every
few for from further get got had has have having he her here hers him his how i if in into is
it its itself just let me more most much my myself no nor not now of off on once only or other
our ours out over own same she should so some still such than that the their theirs them then
there these they this those through to too under until up us very was we were what when where
which while who whom why will with would you your yours i'm i've i'd it's don't didn't can't
won't wasn't isn't they're there's that's we've you're one two us would've could've really
""".split())

LOCAL_TZ = datetime.now().astimezone().tzinfo  # show times in the local time zone

st.set_page_config(page_title="Trustpilot Review Monitor", layout="wide")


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


def neg_share(df):
    return (df["sentiment"] == "negative").mean() if len(df) else None


def pct(x):
    return "—" if x is None else f"{x:.0%}"


def top_terms(texts, n=15):
    counts = Counter()
    for t in texts:
        words = [w for w in re.findall(r"[a-z']+", t.lower())
                 if len(w) > 2 and w not in STOPWORDS]
        counts.update(words)
        counts.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    return pd.DataFrame(counts.most_common(n), columns=["term", "mentions"])


# ---------- sidebar ----------
st.title("Trustpilot Review Monitor")
st.caption("Live reviews → Kafka → Spark Structured Streaming + MLlib sentiment → PostgreSQL")

try:
    categories = query("SELECT DISTINCT category FROM reviews WHERE category IS NOT NULL "
                       "ORDER BY category")["category"].tolist()
except Exception as e:
    st.error(f"Cannot reach PostgreSQL ({e}). Is `docker compose up -d` running?")
    st.stop()

with st.sidebar:
    st.header("Monitor")
    window_name = st.selectbox("Time window", list(WINDOWS), index=1)
    picked = st.multiselect("Categories", categories, placeholder="All categories")
    company_q = st.text_input("Company contains", placeholder="e.g. tui")
    st.header("Alerts")
    threshold = st.slider("Negative share alert at", 10, 90, 50, step=5, format="%d%%") / 100
    min_reviews = st.number_input("Minimum reviews before alerting", 1, 500, 20)
    refresh = st.slider("Refresh every (s)", 1, 30, 3)

window = WINDOWS[window_name]


def load():
    """Reviews in the current window and, for the deltas, the window before it."""
    where, params = ["TRUE"], {}
    if window:
        where.append("created_at >= now() - make_interval(secs => :span)")
        params["span"] = 2 * window
    if picked:
        where.append("category = ANY(:cats)")
        params["cats"] = picked
    if company_q:
        where.append("company ILIKE :comp")
        params["comp"] = f"%{company_q}%"
    df = query(f"SELECT *, now() AS db_now FROM reviews WHERE {' AND '.join(where)} "
               "ORDER BY created_at", **params)
    if df.empty:
        return df, df, None
    now = df["db_now"].iloc[0]
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    now = pd.Timestamp(now).tz_convert(LOCAL_TZ).tz_localize(None)
    if not window:
        return df, df.iloc[0:0], now
    cut = now - pd.Timedelta(seconds=window)
    return df[df["created_at"] >= cut], df[df["created_at"] < cut], now


def group_stats(df, by):
    g = df.groupby(by).agg(reviews=("id", "size"),
                           negative=("sentiment", lambda s: (s == "negative").sum()),
                           avg_stars=("stars", "mean"))
    g["negative_share"] = g["negative"] / g["reviews"]
    return g.reset_index()


@st.fragment(run_every=refresh)
def live_view():
    cur, prev, now = load()
    if cur.empty:
        st.info(f"No reviews in this window ({window_name.lower()}). "
                "Start the stream with `python run.py`, or pick a longer window.")
        return

    # ---------- KPIs ----------
    k = st.columns(5)
    k[0].metric("Reviews", f"{len(cur):,}",
                delta=f"{len(cur) - len(prev):+,}" if window else None,
                help="In the selected window; the change is against the window before it.")
    last_min = (cur["created_at"] >= now - pd.Timedelta(seconds=60)).sum()
    k[1].metric("Reviews / minute", f"{last_min:,}", help="Reviews in the last 60 seconds.")
    ns, ns_prev = neg_share(cur), neg_share(prev)
    k[2].metric("Negative share", pct(ns),
                delta=f"{(ns - ns_prev) * 100:+.1f} pts" if ns_prev is not None else None,
                delta_color="inverse")
    stars, stars_prev = cur["stars"].mean(), prev["stars"].mean() if len(prev) else None
    k[3].metric("Average stars", f"{stars:.2f} ★" if pd.notna(stars) else "—",
                delta=f"{stars - stars_prev:+.2f}" if stars_prev is not None
                and pd.notna(stars_prev) else None)

    cats = group_stats(cur, "category")
    comps = group_stats(cur, ["company", "category"])
    alert_cats = cats[(cats["reviews"] >= min_reviews) & (cats["negative_share"] >= threshold)]
    alert_comps = comps[(comps["reviews"] >= min_reviews) & (comps["negative_share"] >= threshold)]
    k[4].metric("Active alerts", len(alert_cats) + len(alert_comps))

    # ---------- alerts ----------
    if len(alert_cats) or len(alert_comps):
        with st.container(border=True):
            st.markdown(f"**Alerts**: negative share ≥ {threshold:.0%} "
                        f"with at least {min_reviews} reviews in the window")
            for r in alert_cats.sort_values("negative_share", ascending=False).itertuples():
                st.error(f"Category **{r.category}**: {r.negative_share:.0%} negative "
                         f"({r.negative} of {r.reviews} reviews, {r.avg_stars:.1f} ★ average)")
            for r in (alert_comps.sort_values(["negative_share", "reviews"], ascending=False)
                      .head(10).itertuples()):
                st.warning(f"Company **{r.company}** ({r.category}): {r.negative_share:.0%} "
                           f"negative ({r.negative} of {r.reviews} reviews)")
    else:
        st.success(f"No alerts: no category or company with at least {min_reviews} reviews "
                   f"is at or above {threshold:.0%} negative.")

    # ---------- trends ----------
    total = (cur["created_at"].max() - cur["created_at"].min()).total_seconds()
    bucket = next((b for b in BUCKETS if total / b <= 40), BUCKETS[-1])
    t = cur.assign(time=cur["created_at"].dt.floor(f"{bucket}s"))
    vol = t.groupby(["time", "sentiment"]).size().reset_index(name="reviews")
    share = t.groupby("time")["sentiment"].apply(lambda s: (s == "negative").mean()) \
             .reset_index(name="negative_share")

    left, right = st.columns(2)
    with left:
        st.subheader("Review volume by sentiment")
        st.caption(f"Reviews per {bucket} s" if bucket < 60 else f"Reviews per {bucket // 60} min")
        chart = alt.Chart(vol).mark_bar().encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("reviews:Q", title="reviews"),
            color=alt.Color("sentiment:N", scale=alt.Scale(domain=SENTIMENTS,
                            range=[COLORS[s] for s in SENTIMENTS]), legend=alt.Legend(orient="top")),
            order=alt.Order("sentiment:N"),
            tooltip=["time:T", "sentiment:N", "reviews:Q"],
        )
        st.altair_chart(chart.properties(height=280), width="stretch")
    with right:
        st.subheader("Negative share over time")
        st.caption(f"Dashed line: alert threshold ({threshold:.0%})")
        line = alt.Chart(share).mark_line(point=True, color=COLORS["negative"]).encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("negative_share:Q", title="negative share", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=["time:T", alt.Tooltip("negative_share:Q", format=".0%")],
        )
        rule = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(
            strokeDash=[6, 4], color="#555").encode(y="y:Q")
        st.altair_chart((line + rule).properties(height=280), width="stretch")

    # ---------- categories and companies ----------
    pct_col = st.column_config.ProgressColumn("Negative share", format="percent",
                                              min_value=0, max_value=1)
    stars_col = st.column_config.NumberColumn("Avg ★", format="%.2f")
    left, right = st.columns(2)
    with left:
        st.subheader("Categories")
        st.dataframe(cats.sort_values("negative_share", ascending=False),
                     hide_index=True, width="stretch", height=380,
                     column_order=["category", "reviews", "negative", "negative_share", "avg_stars"],
                     column_config={"negative_share": pct_col, "avg_stars": stars_col,
                                    "category": "Category", "reviews": "Reviews",
                                    "negative": "Negative"})
    with right:
        st.subheader("Companies with the most negative reviews")
        worst = comps[comps["negative"] > 0].sort_values(["negative", "negative_share"],
                                                          ascending=False).head(15)
        st.dataframe(worst, hide_index=True, width="stretch", height=380,
                     column_order=["company", "category", "reviews", "negative",
                                   "negative_share", "avg_stars"],
                     column_config={"negative_share": pct_col, "avg_stars": stars_col,
                                    "company": "Company", "category": "Category",
                                    "reviews": "Reviews", "negative": "Negative"})

    # ---------- what negative reviews are about ----------
    neg = cur[cur["sentiment"] == "negative"]
    left, right = st.columns([2, 3])
    with left:
        st.subheader("What negative reviews mention")
        terms = top_terms((neg["title"].fillna("") + " " + neg["text"]).tolist())
        if terms.empty:
            st.caption("No negative reviews in this window.")
        else:
            st.altair_chart(alt.Chart(terms).mark_bar(color=COLORS["negative"]).encode(
                x=alt.X("mentions:Q", title="mentions"),
                y=alt.Y("term:N", sort="-x", title=None),
                tooltip=["term:N", "mentions:Q"],
            ).properties(height=420), width="stretch")
    with right:
        st.subheader("Latest negative reviews")
        with st.container(height=440):
            for r in neg.sort_values("created_at", ascending=False).head(12).itertuples():
                stars_txt = "★" * int(r.stars) + "☆" * (5 - int(r.stars)) if pd.notna(r.stars) else ""
                st.markdown(f"**{r.company}** · {r.category} · {stars_txt} · "
                            f"{r.created_at:%H:%M:%S}  \n"
                            f"**{r.title or ''}**  \n{r.text[:300]}{'…' if len(r.text) > 300 else ''}")
                st.divider()

    # ---------- live feed ----------
    st.subheader("Live feed")
    feed = cur.sort_values("created_at", ascending=False).head(25).copy()
    feed["time"] = feed["created_at"].dt.strftime("%H:%M:%S")
    st.dataframe(feed[["time", "sentiment", "stars", "company", "category", "title", "text"]],
                 hide_index=True, width="stretch",
                 column_config={"stars": st.column_config.NumberColumn("★", format="%d"),
                                "text": st.column_config.TextColumn("Review", width="large")})


live_view()
