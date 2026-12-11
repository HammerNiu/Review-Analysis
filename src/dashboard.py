"""Monitor the PostgreSQL output of the Trustpilot dataset replay."""

import logging
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from html import escape
from math import ceil
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db  # noqa: E402
from fetch_reviews import star_label  # noqa: E402

SENTIMENTS = ["positive", "neutral", "negative"]
COLORS = {"positive": "#59DAC7", "neutral": "#90A7C5", "negative": "#FF8393"}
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

LOGGER = logging.getLogger(__name__)
VIEWS = ("Overview", "Rankings", "Complaints", "Review feed")

st.set_page_config(page_title="Trustpilot Review Monitor", layout="wide",
                   initial_sidebar_state="collapsed")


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


def top_terms(texts, n=15):
    counts = Counter()
    for t in texts:
        words = [w for w in re.findall(r"[a-z']+", t.lower())
                 if len(w) > 2 and w not in STOPWORDS]
        counts.update(words)
        counts.update(f"{a} {b}" for a, b in zip(words, words[1:]))
    return pd.DataFrame(counts.most_common(n), columns=["term", "mentions"])


STYLES = """
<style>
:root {
    --monitor-panel: #101925;
    --monitor-border: #28384c;
    --monitor-text: #eff4fa;
    --monitor-muted: #a9b9cc;
    --monitor-mint: #79ded3;
    --monitor-red: #ff8393;
    --monitor-mono: ui-monospace, SFMono-Regular, Consolas, monospace;
}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 80% 0%, #142437 0%, #0b111a 45%);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stMainBlockContainer"] {
    max-width: 1760px; padding: 2.15rem clamp(1rem, 3vw, 3.75rem) 1.5rem;
}
[data-testid="stVerticalBlock"] { gap: .72rem; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--monitor-border); }
.st-key-volume, .st-key-share, .st-key-distribution, .st-key-alerts, .st-key-preview,
.st-key-categories, .st-key-companies, .st-key-keywords, .st-key-negative,
.st-key-feed {
    background: var(--monitor-panel);
}
.monitor-brand {
    display: flex; align-items: center; gap: 1rem;
    padding: .15rem 0 .8rem; border-bottom: 1px solid var(--monitor-border);
}
.monitor-mark {
    flex: none; width: 2.85rem; height: 2.85rem; display: grid; place-items: center;
    background: #142e37; border: 1px solid #375d67; border-radius: 10px;
}
.monitor-mark i {
    display: inline-block; width: 3px; border-radius: 3px; background: var(--monitor-mint);
    vertical-align: middle; margin: 0 2px;
}
.monitor-eyebrow {
    color: var(--monitor-mint); font: 650 .77rem var(--monitor-mono);
    letter-spacing: .12em; text-transform: uppercase;
}
.monitor-brand h1 {
    color: var(--monitor-text); font-size: clamp(1.7rem, 3.2vw, 2.7rem);
    line-height: 1.07; letter-spacing: -.045em; margin: .2rem 0; padding: 0;
}
.monitor-brand p { color: var(--monitor-muted); font-size: 1rem; margin: .32rem 0 0; }
[data-testid="stSegmentedControl"] button p,
[data-testid="stPopoverButton"] p { font-size: .96rem; }
.monitor-status {
    display: flex; flex-wrap: wrap; align-items: center; gap: .4rem 1.15rem;
    padding: .56rem .84rem; background: #111d2a; border: 1px solid var(--monitor-border);
    border-radius: 8px; color: var(--monitor-muted); font: .84rem var(--monitor-mono);
}
.monitor-status strong { color: var(--monitor-text); }
.monitor-status .monitor-health { color: var(--monitor-mint); font-weight: 700; }
.monitor-status .monitor-health.offline { color: var(--monitor-red); }
.monitor-status .monitor-health::before {
    content: ""; display: inline-block; width: .45rem; height: .45rem;
    border-radius: 50%; background: currentColor; margin-right: .48rem; vertical-align: 1px;
}
.monitor-status .monitor-health.arriving::before { animation: monitor-pulse 1.2s ease-out 1; }
@keyframes monitor-pulse {
    from { box-shadow: 0 0 0 0 #79ded38c; }
    to { box-shadow: 0 0 0 7px #79ded300; }
}
@media (prefers-reduced-motion: reduce) {
    .monitor-status .monitor-health.arriving::before { animation: none; }
}
.monitor-kpis {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .65rem;
}
.monitor-kpi {
    padding: .72rem .85rem .66rem; border: 1px solid var(--monitor-border);
    border-top: 2px solid var(--metric-accent); border-radius: 9px;
    background: linear-gradient(140deg, #182535 0%, #101925 70%);
}
.monitor-kpi-label { color: var(--monitor-muted); font-size: .94rem; font-weight: 650; }
.monitor-kpi-value {
    font: 720 clamp(1.55rem, 3.25vw, 2.85rem)/1.12 var(--monitor-mono);
    color: var(--monitor-text); letter-spacing: -.07em; padding: .06rem 0;
}
.monitor-kpi-note { color: var(--monitor-muted); font-size: .83rem; line-height: 1.22; }
.monitor-kpi-note b { color: var(--monitor-text); font-family: var(--monitor-mono); }
.monitor-heading h2 {
    font-size: 1.16rem; line-height: 1.18; padding: 0; margin: 0; letter-spacing: -.02em;
}
.monitor-heading p { color: var(--monitor-muted); font-size: .87rem; margin: .23rem 0 0; }
.st-key-preview .monitor-heading {
    display: flex; flex-wrap: wrap; align-items: baseline; gap: .2rem .8rem;
}
.st-key-preview .monitor-heading p { margin: 0; }
.monitor-distribution { list-style: none; margin: 0; padding: 0; }
.monitor-distribution li {
    display: grid; grid-template-columns: .62rem 1fr auto; align-items: center;
    gap: .49rem; padding: .1rem 0; font-size: .96rem; line-height: 1.22;
}
.monitor-distribution i { width: .62rem; height: .62rem; background: var(--sentiment); border-radius: 2px; }
.monitor-distribution strong { font: 700 .94rem var(--monitor-mono); }
.monitor-alert-list { max-height: 177px; overflow-y: auto; padding-right: .24rem; }
.monitor-alert {
    display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: .35rem;
    padding: .42rem .55rem; margin-bottom: .32rem; border-radius: 5px;
    border-left: 2px solid var(--monitor-red); background: #271d2a;
}
.monitor-alert strong { font-size: .91rem; overflow-wrap: anywhere; }
.monitor-alert small { display: block; font-size: .8rem; font-weight: 400; color: var(--monitor-muted); }
.monitor-alert span { color: var(--monitor-red); font: 700 1rem var(--monitor-mono); }
.monitor-empty {
    padding: .72rem .82rem; border-radius: 6px; background: #152634;
    color: var(--monitor-muted); font-size: .86rem;
}
.monitor-empty strong { display: block; color: var(--monitor-text); margin-bottom: .24rem; }
.monitor-table-wrap { overflow: auto; max-height: 420px; }
.monitor-table { width: 100%; border-collapse: collapse; text-align: left; font-size: .94rem; }
.monitor-table th {
    position: sticky; top: 0; background: #172434; color: var(--monitor-muted);
    font: 650 .78rem var(--monitor-mono); text-transform: uppercase; letter-spacing: .05em;
}
.monitor-table th, .monitor-table td { padding: .42rem .58rem; vertical-align: top; }
.monitor-table td { border-bottom: 1px solid var(--monitor-border); }
.monitor-table tr:last-child td { border-bottom: 0; }
.monitor-table td:first-child, .monitor-stars { font-family: var(--monitor-mono); white-space: nowrap; }
.monitor-table td:nth-child(2) { min-width: 9rem; max-width: 16rem; overflow-wrap: anywhere; }
.monitor-company { font-weight: 650; }
.monitor-category { color: var(--monitor-muted); display: block; font-size: .8rem; }
.monitor-stars { color: #ffd491; }
.monitor-pill {
    display: inline-block; color: var(--sentiment); background: #1b2838; border: 1px solid #334457;
    border-radius: 4px; padding: .1rem .38rem; font: 650 .8rem var(--monitor-mono);
}
.monitor-mismatch {
    display: inline-block; color: #ffd491; background: #33291b; border: 1px solid #70582e;
    border-radius: 4px; padding: .1rem .38rem; font: 650 .8rem var(--monitor-mono);
}
.monitor-rating-label {
    color: var(--monitor-muted); margin-left: .38rem; font-size: .8rem; white-space: nowrap;
}
.monitor-table summary { cursor: pointer; font-weight: 600; overflow-wrap: anywhere; }
.monitor-table details p {
    color: var(--monitor-muted); margin: .32rem 0 0; white-space: pre-wrap;
    overflow-wrap: anywhere;
}
@media (max-width: 860px) {
    .monitor-kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 500px) {
    .monitor-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .monitor-brand { align-items: flex-start; }
}
@media (min-width: 900px) and (max-height: 820px) {
    [data-testid="stMainBlockContainer"] { padding-top: 1.35rem; padding-bottom: .25rem; }
    [data-testid="stVerticalBlock"] { gap: .47rem; }
    .monitor-brand { padding-bottom: .55rem; }
    .monitor-brand h1 { font-size: 2.2rem; }
    .monitor-kpi { padding-top: .55rem; padding-bottom: .5rem; }
    .monitor-kpi-value { font-size: 2.5rem; }
    .monitor-alert-list { max-height: 145px; }
    .monitor-table th, .monitor-table td { padding-top: .32rem; padding-bottom: .32rem; }
    .st-key-preview .monitor-table td:nth-child(2) { max-width: none; }
    .st-key-preview .monitor-category { display: inline; margin-left: .3rem; }
    .st-key-preview .monitor-table tbody tr:nth-child(n+3) { display: none; }
}
</style>
"""


def load(window, picked, company_q):
    """Load the selected window and its comparison window using the database clock."""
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
               "ORDER BY created_at DESC, id DESC", **params)
    if df.empty:
        return df, df, None
    now = pd.Timestamp(df["db_now"].iloc[0]).tz_convert("UTC")
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
    if not window:
        return df, df.iloc[0:0], now
    cut = now - pd.Timedelta(seconds=window)
    return df[df["created_at"] >= cut], df[df["created_at"] < cut], now


def group_stats(df, by):
    groups = df.groupby(by).agg(reviews=("id", "size"),
                                negative=("sentiment", lambda s: (s == "negative").sum()),
                                avg_stars=("stars", "mean"))
    groups["negative_share"] = groups["negative"] / groups["reviews"]
    return groups.reset_index()


def safe(value, fallback="—"):
    return escape(str(value)) if pd.notna(value) and str(value) else fallback


def panel_heading(title, description):
    st.html(f'<div class="monitor-heading"><h2>{title}</h2><p>{description}</p></div>')


def empty_message(title, description):
    st.html(f'<div class="monitor-empty"><strong>{title}</strong>{description}</div>')


def render_status(cur, filters, refresh, paused, online=True):
    checked = datetime.now(timezone.utc)
    newest = None if cur.empty else cur.iloc[0]
    marker = None if newest is None else (newest["created_at"], int(newest["id"]))
    previous = st.session_state.get("last_replay_poll")
    arriving = (online and not paused and marker is not None and previous is not None
                and previous[0] == filters and (previous[1] is None or marker > previous[1]))
    if online:
        st.session_state["last_replay_poll"] = (filters, marker)

    health = "PostgreSQL unavailable"
    if online:
        health = "Refresh paused" if paused else "New reviews received" if arriving else "Polling PostgreSQL"
    state = "offline" if not online else "arriving" if arriving else ""
    latest = "—" if newest is None else newest["created_at"].strftime("%b %d · %H:%M:%S UTC")
    interval = "Manual" if paused else f"{refresh}s"
    st.html(f"""
        <div class="monitor-status">
            <span class="monitor-health {state}">{health}</span>
            <span>Refresh <strong>{interval}</strong></span>
            <span>Checked <strong>{checked:%H:%M:%S} UTC</strong></span>
            <span>Latest processed <strong>{latest}</strong></span>
        </div>
    """)


def metric(label, value, note, accent, delta=None):
    comparison = f"<b>{delta}</b> · " if delta is not None else ""
    return f"""
        <div class="monitor-kpi" style="--metric-accent:{accent}">
            <div class="monitor-kpi-label">{label}</div>
            <div class="monitor-kpi-value">{value}</div>
            <div class="monitor-kpi-note">{comparison}{note}</div>
        </div>
    """


def render_metrics(cur, prev, now, window, alert_count):
    last_minute = (cur["created_at"] >= now - pd.Timedelta(seconds=60)).sum() if len(cur) else 0
    ns, ns_prev = neg_share(cur), neg_share(prev)
    stars = cur["stars"].mean() if len(cur) else None
    stars_prev = prev["stars"].mean() if len(prev) else None
    volume_delta = f"{len(cur) - len(prev):+,}" if window and len(cur) else None
    share_delta = f"{(ns - ns_prev) * 100:+.1f} pp" if ns is not None and ns_prev is not None else None
    stars_delta = f"{stars - stars_prev:+.2f}" if pd.notna(stars) and pd.notna(stars_prev) else None
    cards = [
        metric("Reviews", f"{len(cur):,}", "vs previous window" if volume_delta else "Selected window",
               "#79ded3", volume_delta),
        metric("Reviews / minute", f"{last_minute:,}", "Last 60 seconds", "#9ab5ff"),
        metric("Negative share", f"{ns:.1%}" if ns is not None else "—",
               "vs previous window" if share_delta else "Model-predicted sentiment", "#ff8393", share_delta),
        metric("Average rating", f"{stars:.2f}" if pd.notna(stars) else "—",
               "vs previous window" if stars_delta else "Out of 5 stars", "#ffd491", stars_delta),
        metric("Active alerts", f"{alert_count:,}", "Categories and companies",
               "#ff8393" if alert_count else "#79ded3"),
    ]
    st.html(f'<div class="monitor-kpis">{"".join(cards)}</div>')


def style_chart(chart, height):
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(labelColor="#b8c8db", titleColor="#b8c8db", gridColor="#26364a",
                        domain=False, ticks=False, labelFontSize=13, labelPadding=5)
        .configure_legend(labelColor="#d4dfed", labelFontSize=13, symbolSize=90)
    )


def render_trends(cur, threshold):
    volume_col, share_col = st.columns(2)
    if not cur.empty:
        span = (cur["created_at"].max() - cur["created_at"].min()).total_seconds()
        bucket = next((b for b in BUCKETS if span / b <= 40),
                      ceil(span / (40 * 3600)) * 3600)
        cadence = f"{bucket}s" if bucket < 60 else f"{bucket // 60} min"
        t = cur.assign(time=cur["created_at"].dt.floor(f"{bucket}s"))
        vol = t.groupby(["time", "sentiment"]).size().reset_index(name="reviews")
        vol["sentiment"] = vol["sentiment"].str.capitalize()
        vol["bucket_start"] = vol["time"].dt.strftime("%b %d, %H:%M:%S UTC")
        share = t.groupby("time")["sentiment"].apply(lambda s: (s == "negative").mean())
        share = share.reset_index(name="negative_share")
        share["bucket_start"] = share["time"].dt.strftime("%b %d, %H:%M:%S UTC")
        time_format = "%b %d" if span >= 86400 else "%H:%M" if span >= 600 else "%H:%M:%S"
        time_axis = alt.X("time:T", title=None, scale=alt.Scale(type="utc", padding=7),
                          axis=alt.Axis(format=time_format, tickCount=4, labelAngle=0,
                                        labelOverlap="greedy", labelSeparation=8))
    with volume_col, st.container(border=True, key="volume"):
        panel_heading("Review volume", f"Sentiment counts per {cadence} · UTC" if len(cur)
                      else "Sentiment counts by processing time")
        if cur.empty:
            empty_message("Waiting for reviews", "Start the replay or choose a wider time window.")
        else:
            chart = alt.Chart(vol).mark_bar(size=7, cornerRadiusEnd=2).encode(
                x=time_axis,
                y=alt.Y("reviews:Q", title=None, axis=alt.Axis(tickCount=4, tickMinStep=1)),
                color=alt.Color("sentiment:N", title=None,
                                scale=alt.Scale(domain=[s.capitalize() for s in SENTIMENTS],
                                                range=[COLORS[s] for s in SENTIMENTS]),
                                legend=alt.Legend(orient="top", direction="horizontal")),
                tooltip=[alt.Tooltip("bucket_start:N", title="Bucket start"),
                         alt.Tooltip("sentiment:N", title="Sentiment"),
                         alt.Tooltip("reviews:Q", title="Reviews")],
            )
            st.altair_chart(style_chart(chart, 165), theme=None)
    with share_col, st.container(border=True, key="share"):
        panel_heading("Negative trend", f"Dashed line = {threshold:.0%} alert threshold · UTC")
        if cur.empty:
            empty_message("Waiting for reviews", "Negative share appears after a review is processed.")
        else:
            base = alt.Chart(share).encode(
                x=time_axis,
                y=alt.Y("negative_share:Q", title=None, axis=alt.Axis(format="%", values=[0, .5, 1]),
                        scale=alt.Scale(domain=[0, 1])),
            )
            area = base.mark_area(color=COLORS["negative"], opacity=.1)
            point = alt.OverlayMarkDef(color=COLORS["negative"], filled=True, size=26)
            line = base.mark_line(color=COLORS["negative"], strokeWidth=2.4, point=point).encode(
                tooltip=[alt.Tooltip("bucket_start:N", title="Bucket start"),
                         alt.Tooltip("negative_share:Q", title="Negative share", format=".1%")],
            )
            rule = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(
                strokeDash=[5, 4], color="#ffd491", opacity=.8).encode(y="threshold:Q")
            st.altair_chart(style_chart(area + rule + line, 165), theme=None)


def render_distribution(cur):
    with st.container(border=True, key="distribution"):
        panel_heading("Sentiment mix", "Model predictions")
        counts = cur["sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0)
        total = counts.sum()
        if not total:
            empty_message("Waiting for predictions", "Sentiment shares appear as reviews are processed.")
            return

        data = counts.rename_axis("sentiment").reset_index(name="reviews")
        data["share"] = data["reviews"] / total
        data["position"] = range(len(data))
        data["sentiment"] = data["sentiment"].str.capitalize()
        chart = alt.Chart(data).mark_arc(innerRadius=28, outerRadius=43, y=48,
                                        stroke="#101925", strokeWidth=1.5).encode(
            theta=alt.Theta("reviews:Q", stack=True),
            order=alt.Order("position:Q"),
            color=alt.Color("sentiment:N", scale=alt.Scale(domain=data["sentiment"].tolist(),
                            range=[COLORS[s] for s in SENTIMENTS]), legend=None),
            tooltip=[alt.Tooltip("sentiment:N", title="Sentiment"),
                     alt.Tooltip("reviews:Q", title="Reviews", format=","),
                     alt.Tooltip("share:Q", title="Share", format=".1%")],
        )
        st.altair_chart(style_chart(chart, 98), theme=None)
        labels = [
            f'<li><i aria-hidden="true" style="--sentiment:{COLORS[sentiment]}"></i>'
            f'<span>{sentiment.capitalize()}</span><strong>{count / total:.1%}</strong></li>'
            for sentiment, count in counts.items()
        ]
        st.html(f'<ul class="monitor-distribution" aria-label="Sentiment shares">{"".join(labels)}</ul>')


def render_alerts(alert_cats, alert_comps, threshold, min_reviews, has_reviews):
    with st.container(border=True, key="alerts"):
        panel_heading("Negative alerts", f"≥ {threshold:.0%} negative · ≥ {min_reviews} reviews")
        if not has_reviews:
            empty_message("Awaiting data", "Alerts are evaluated when reviews are available.")
        elif alert_cats.empty and alert_comps.empty:
            empty_message("No active alerts", "No group meets both alert conditions.")
        else:
            rows = []
            categories = alert_cats.sort_values("negative_share", ascending=False)
            companies = alert_comps.sort_values(["negative_share", "reviews"], ascending=False)
            for r in categories.itertuples():
                rating = f" · {r.avg_stars:.1f} / 5" if pd.notna(r.avg_stars) else ""
                rows.append((safe(r.category), f"Category · {r.negative:,} / {r.reviews:,}{rating}",
                             r.negative_share))
            for r in companies.head(10).itertuples():
                detail = f"{safe(r.category)} · {r.negative:,} / {r.reviews:,}"
                rows.append((safe(r.company), detail, r.negative_share))
            items = [
                f'<div class="monitor-alert"><strong>{name}<small>{detail}</small></strong>'
                f'<span>{share:.0%}</span></div>'
                for name, detail, share in rows
            ]
            st.html(f'<div class="monitor-alert-list" tabindex="0" aria-label="Alert details">'
                    f'{"".join(items)}</div>')
            if len(companies) > 10:
                st.caption("Showing the 10 highest-share company alerts.")


def render_rankings(cats, comps):
    columns = {
        "category": "Category", "company": "Company", "reviews": "Reviews", "negative": "Negative",
        "negative_share": st.column_config.ProgressColumn("Negative %", format="percent",
                                                          min_value=0, max_value=1),
        "avg_stars": st.column_config.NumberColumn("Avg. rating", format="%.2f"),
    }
    common = ["category", "reviews", "negative", "negative_share", "avg_stars"]
    left, right = st.columns([1, 1.3])
    with left, st.container(border=True, key="categories"):
        panel_heading("Category rankings", "Sorted by negative share")
        st.dataframe(cats.sort_values("negative_share", ascending=False), hide_index=True,
                     height=394, column_order=common, column_config=columns)
    with right, st.container(border=True, key="companies"):
        panel_heading("Company rankings", "Top 15 by negative review count")
        worst = comps[comps["negative"] > 0].sort_values(["negative", "negative_share"],
                                                        ascending=False).head(15)
        st.dataframe(worst, hide_index=True, height=394,
                     column_order=["company", *common], column_config=columns)


def render_feed(reviews, limit, empty_title, empty_description, show_full_text=True):
    if reviews.empty:
        empty_message(empty_title, empty_description)
        return
    rows = []
    for r in reviews.head(limit).itertuples():
        color = COLORS.get(r.sentiment, COLORS["neutral"])
        rating = f"{int(r.stars)} / 5" if pd.notna(r.stars) else "—"
        mismatch = ""
        if pd.notna(r.stars) and r.stars in (1, 2, 3, 4, 5) and r.sentiment in SENTIMENTS:
            rating_label = star_label(r.stars)
            if rating_label != r.sentiment:
                mismatch = (' <span class="monitor-mismatch">Rating mismatch</span>'
                            f'<span class="monitor-rating-label">{rating_label.capitalize()} by stars</span>')
        time_label = r.created_at.strftime("%b %d · %H:%M:%S" if show_full_text else "%H:%M:%S")
        if show_full_text:
            title = safe(r.title, "Read review")
            review = f"<details><summary>{title}</summary><p>{safe(r.text)}</p></details>"
        else:
            excerpt = r.title if pd.notna(r.title) and r.title else r.text
            review = safe(excerpt[:105] + ("…" if len(excerpt) > 105 else ""))
        rows.append(f"""
            <tr><td>{time_label}</td>
                <td><span class="monitor-company">{safe(r.company)}</span>
                    <span class="monitor-category">{safe(r.category)}</span></td>
                <td><span class="monitor-pill" style="--sentiment:{color}">
                    {safe(r.sentiment.capitalize())}</span>{mismatch}</td>
                <td class="monitor-stars">{rating}</td><td>{review}</td>
            </tr>
        """)
    st.html(f"""
        <div class="monitor-table-wrap" tabindex="0" aria-label="Latest processed reviews">
            <table class="monitor-table">
                <thead><tr><th scope="col">Time (UTC)</th><th scope="col">Company</th>
                <th scope="col">Model sentiment</th><th scope="col">Rating</th>
                <th scope="col">Review</th></tr></thead>
                <tbody>{"".join(rows)}</tbody>
            </table>
        </div>
    """)


def render_complaints(cur):
    neg = cur[cur["sentiment"] == "negative"]
    left, right = st.columns([2, 3])
    with left, st.container(border=True, key="keywords"):
        panel_heading("Complaint keywords", "Top 15 words and phrases in model-negative reviews")
        terms = top_terms((neg["title"].fillna("") + " " + neg["text"]).tolist())
        if terms.empty:
            empty_message("No keywords yet", "Keywords appear when there is negative review text to count.")
        else:
            chart = alt.Chart(terms).mark_bar(color=COLORS["negative"], cornerRadiusEnd=4).encode(
                x=alt.X("mentions:Q", title="Mentions", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("term:N", sort="-x", title=None),
                tooltip=[alt.Tooltip("term:N", title="Term"), alt.Tooltip("mentions:Q", title="Mentions")],
            )
            st.altair_chart(style_chart(chart, 345), theme=None)
    with right, st.container(border=True, key="negative"):
        panel_heading("Latest negative reviews", "Up to 12 reviews · expand a title to read the full review")
        render_feed(neg, 12, "No negative reviews", "No model-negative reviews match the current filters.")


st.html(STYLES)
st.html("""
    <div class="monitor-brand">
        <div class="monitor-mark" aria-hidden="true">
            <span><i style="height:10px"></i><i style="height:21px"></i><i style="height:14px"></i></span>
        </div>
        <div>
            <div class="monitor-eyebrow">EECS 6863 · Big Data Analytics</div>
            <h1>Trustpilot Review Monitor</h1>
            <p>Simulated live stream from the Trustpilot dataset. No live website scraping.</p>
        </div>
    </div>
""")

try:
    categories = query("SELECT DISTINCT category FROM reviews WHERE category IS NOT NULL "
                       "ORDER BY category")["category"].tolist()
except SQLAlchemyError:
    LOGGER.warning("Could not load dashboard categories", exc_info=True)
    categories = []

nav, window_col, filters_col = st.columns([3.4, 1.45, 1], vertical_alignment="center")
with nav:
    view = st.segmented_control("Dashboard view", VIEWS, default="Overview", label_visibility="collapsed")
with window_col:
    window_name = st.selectbox("Time window", list(WINDOWS), index=1, label_visibility="collapsed")
with filters_col, st.popover("Filters & alerts", use_container_width=True):
    picked = st.multiselect("Categories", categories, placeholder="All categories")
    company_q = st.text_input("Company contains", placeholder="e.g. tui")
    threshold = st.slider("Negative share alert threshold", 10, 90, 50, step=5, format="%d%%") / 100
    min_reviews = st.number_input("Minimum reviews before alerting", 1, 500, 20)
    refresh = st.slider("Refresh interval (seconds)", 1, 30, 3)
    paused = st.toggle("Pause auto-refresh", help="Pause polling while reading full reviews.")
    if not categories:
        st.button("Reload category options")


@st.fragment(run_every=None if paused else refresh)
def live_view():
    window = WINDOWS[window_name]
    filters = (window, tuple(picked), company_q)
    try:
        cur, prev, now = load(window, picked, company_q)
    except SQLAlchemyError:
        LOGGER.warning("Dashboard poll failed", exc_info=True)
        render_status(pd.DataFrame(), filters, refresh, paused, online=False)
        retry = "Resume auto-refresh to retry automatically." if paused else "The dashboard will retry automatically."
        st.error("Unable to read reviews from PostgreSQL. Start the project with "
                 f"`python run.py`. {retry}")
        return

    render_status(cur, filters, refresh, paused)
    if view == "Review feed":
        with st.container(border=True, key="feed"):
            panel_heading("Review feed", "Up to 25 latest reviews · expand a title to read the full review. "
                          "Rating mismatch flags a review for inspection. Star-based labels use "
                          "1–2 = Negative, 3 = Neutral, 4–5 = Positive. Star ratings approximate sentiment.")
            render_feed(cur, 25, "No matching reviews", "Start the replay or adjust the time window and filters.")
        return
    if view == "Complaints":
        render_complaints(cur)
        return

    cats = group_stats(cur, "category")
    comps = group_stats(cur, ["company", "category"])
    if view == "Rankings":
        render_rankings(cats, comps)
        return

    alert_cats = cats[(cats["reviews"] >= min_reviews) & (cats["negative_share"] >= threshold)]
    alert_comps = comps[(comps["reviews"] >= min_reviews) & (comps["negative_share"] >= threshold)]
    render_metrics(cur, prev, now, window, len(alert_cats) + len(alert_comps))
    trends, distribution, alerts = st.columns([2.85, 1, 1.05])
    with trends:
        render_trends(cur, threshold)
    with distribution:
        render_distribution(cur)
    with alerts:
        render_alerts(alert_cats, alert_comps, threshold, min_reviews, not cur.empty)
    with st.container(border=True, key="preview"):
        panel_heading("Latest reviews", "Open Review feed to read full reviews")
        render_feed(cur, 3, "No matching reviews", "Start the replay with python run.py or adjust the time window and filters.",
                    show_full_text=False)


live_view()
