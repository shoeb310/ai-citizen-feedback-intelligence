"""
Phase 5: Interactive Streamlit Dashboard.

A clean, non-technical web interface on top of our Phases 1–4 pipeline.
Run locally with:
    streamlit run app.py

When deployed on Streamlit Community Cloud, if `data/feedback.db` doesn't exist
yet, the app automatically seeds itself with the 2025 sample dataset so visitors
see a working dashboard immediately.
"""

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.ai_classifier import classify_single_comment, run_classification
from src.db import DB_PATH, get_connection, init_db
from src.generate_sample_data import generate_dataset
from src.ingest_clean import run_ingestion
from src.report_generator import (
    DEFAULT_HTML,
    DEFAULT_PDF,
    SENTIMENT_COLORS,
    generate_region_takeaways,
    generate_reports,
)
from src.trend_detector import run_anomaly_detection

st.set_page_config(
    page_title="Citizen Feedback & Trend Intelligence",
    page_icon="📊",
    layout="wide",
)

sns.set_theme(style="whitegrid", font_scale=0.92)


def ensure_data_ready() -> None:
    """
    On a fresh deploy (e.g., Streamlit Community Cloud), build the starter
    2025 dataset once so the dashboard never opens to an empty screen.
    """
    init_db(DB_PATH)
    conn = get_connection(DB_PATH)
    try:
        count = conn.execute("SELECT COUNT(*) FROM ai_analysis").fetchone()[0]
    finally:
        conn.close()

    if count == 0:
        with st.spinner("Setting up starter 2025 dataset for first launch..."):
            sample_csv = Path(__file__).resolve().parent / "data" / "sample_feedback.csv"
            if not sample_csv.exists():
                generate_dataset()
            run_ingestion(sample_csv, DB_PATH)
            # Use fast offline classification for the 478-row starter seed so cloud boot takes ~1 second
            # (Live Gemini 3.5 Flash-Lite is still used for single-comment tests & CSV uploads!)
            run_classification(DB_PATH, force_offline=True)
            run_anomaly_detection(DB_PATH)
            generate_reports(DB_PATH)


@st.cache_data(ttl=60)
def load_dashboard_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load joined feedback, weekly metrics, and anomalies from SQLite."""
    conn = get_connection(DB_PATH)
    try:
        feedback_df = pd.read_sql_query(
            """
            SELECT
                c.response_id,
                c.feedback_date,
                c.week_start,
                c.region,
                c.csat_rating,
                c.nps_score,
                c.nps_group,
                c.comment,
                a.category,
                a.sentiment,
                a.urgency,
                a.short_summary,
                a.model_used
            FROM clean_feedback c
            INNER JOIN ai_analysis a ON c.row_hash = a.row_hash
            ORDER BY c.feedback_date DESC
            """,
            conn,
        )
        metrics_df = pd.read_sql_query(
            "SELECT * FROM weekly_metrics ORDER BY week_start, region",
            conn,
        )
        anomalies_df = pd.read_sql_query(
            "SELECT * FROM anomalies ORDER BY z_score DESC, current_volume DESC",
            conn,
        )
        return feedback_df, metrics_df, anomalies_df
    finally:
        conn.close()


def clear_all_caches() -> None:
    """Refresh cached database reads after uploading new data."""
    load_dashboard_tables.clear()


def compute_kpis(df: pd.DataFrame, alerts_df: pd.DataFrame) -> tuple[int, float, float, int]:
    """Compute top-line KPIs for whatever slice the user filtered."""
    total = len(df)
    csat_series = df["csat_rating"].dropna()
    csat_pct = float((csat_series >= 4).mean() * 100) if len(csat_series) else 0.0

    nps_series = df["nps_group"].dropna()
    if len(nps_series):
        nps_score = float(((nps_series == "Promoter").mean() - (nps_series == "Detractor").mean()) * 100)
    else:
        nps_score = 0.0

    return total, csat_pct, nps_score, len(alerts_df)


def main() -> None:
    ensure_data_ready()
    feedback_df, metrics_df, anomalies_df = load_dashboard_tables()

    st.title("📊 Citizen Feedback & Trend Intelligence")
    st.caption("Turns raw survey comments and ratings into themes, sentiment, anomaly alerts, and executive reports.")

    # --- Sidebar Filters ---
    st.sidebar.header("Filters")

    all_dates = pd.to_datetime(feedback_df["feedback_date"])
    min_date, max_date = all_dates.min().date(), all_dates.max().date()
    date_range = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    regions = sorted(feedback_df["region"].unique())
    selected_regions = st.sidebar.multiselect("Region / Ward", regions, default=regions)

    categories = sorted(feedback_df["category"].unique())
    selected_categories = st.sidebar.multiselect("Category", categories, default=categories)

    sentiments = ["Positive", "Neutral", "Negative"]
    selected_sentiments = st.sidebar.multiselect("Sentiment", sentiments, default=sentiments)

    # Apply filters safely (handle single-date selection while user clicks)
    filtered = feedback_df.copy()
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_str, end_str = date_range[0].isoformat(), date_range[1].isoformat()
        filtered = filtered[(filtered["feedback_date"] >= start_str) & (filtered["feedback_date"] <= end_str)]

    filtered = filtered[
        filtered["region"].isin(selected_regions)
        & filtered["category"].isin(selected_categories)
        & filtered["sentiment"].isin(selected_sentiments)
    ]

    filtered_alerts = anomalies_df[
        anomalies_df["region"].isin(selected_regions)
        & anomalies_df["category"].isin(selected_categories)
    ]

    st.sidebar.divider()
    engine_label = (
        feedback_df["model_used"].value_counts().index[0]
        if not feedback_df.empty
        else "offline-fallback"
    )
    st.sidebar.caption(f"Classifier engine: `{engine_label}`")

    # --- Main Tabs ---
    tab_overview, tab_trends, tab_explorer, tab_report, tab_upload = st.tabs(
        ["Overview", "Trends & Alerts", "Comment Explorer", "Executive Report", "Upload & Live Test"]
    )

    # 1. OVERVIEW TAB
    with tab_overview:
        total, csat_pct, nps_score, alert_count = compute_kpis(filtered, filtered_alerts)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Responses", f"{total:,}")
        c2.metric("CSAT % (Rating ≥ 4)", f"{csat_pct:.1f}%")
        c3.metric("NPS Score", f"{nps_score:+.1f}")
        c4.metric("Active Spike Alerts", f"{alert_count}")

        if filtered.empty:
            st.info("No feedback matches your current filters. Try widening the selection in the sidebar.")
        else:
            col_left, col_right = st.columns(2)
            with col_left:
                st.subheader("Sentiment Breakdown by Region")
                counts = pd.crosstab(filtered["region"], filtered["sentiment"])
                for col in sentiments:
                    if col not in counts.columns:
                        counts[col] = 0
                counts = counts[sentiments]

                fig, ax = plt.subplots(figsize=(6.4, 3.6))
                counts.plot(
                    kind="bar",
                    stacked=True,
                    color=[SENTIMENT_COLORS[s] for s in sentiments],
                    ax=ax,
                    edgecolor="white",
                )
                ax.set_xlabel("")
                ax.set_ylabel("Responses")
                ax.tick_params(axis="x", rotation=0)
                ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            with col_right:
                st.subheader("Top Feedback Categories")
                cat_counts = filtered["category"].value_counts().sort_values(ascending=True)
                fig, ax = plt.subplots(figsize=(6.4, 3.6))
                ax.barh(cat_counts.index, cat_counts.values, color="#2563EB")
                ax.set_xlabel("Responses")
                ax.set_ylabel("")
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

    # 2. TRENDS & ALERTS TAB
    with tab_trends:
        if not filtered_alerts.empty:
            top_alert = filtered_alerts.iloc[0]
            st.error(f"**Top Alert ({top_alert['week_start']}):** {top_alert['message']}")
        else:
            st.success("No major z-score spikes detected for the current filters.")

        if not filtered.empty:
            st.subheader("Weekly Volume by Category")
            weekly_cat = (
                filtered.groupby(["week_start", "category"], as_index=False)
                .size()
                .rename(columns={"size": "count"})
            )
            pivot = weekly_cat.pivot(index="week_start", columns="category", values="count").fillna(0)
            fig, ax = plt.subplots(figsize=(10.5, 3.8))
            for col in pivot.columns:
                ax.plot(pivot.index, pivot[col], marker="o", linewidth=2, markersize=4, label=col)
            ax.set_xlabel("Week Starting")
            ax.set_ylabel("Responses")
            ax.tick_params(axis="x", rotation=35)
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.subheader("Flagged Anomaly Alerts")
        if filtered_alerts.empty:
            st.info("No anomaly alerts for the current filter selection.")
        else:
            st.dataframe(
                filtered_alerts[["week_start", "region", "category", "metric_type", "current_volume", "rolling_mean", "z_score", "message"]],
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("Weekly CSAT % & NPS Trend")
        metric_slice = metrics_df[metrics_df["region"].isin(selected_regions)]
        if not metric_slice.empty:
            overall = (
                metric_slice.groupby("week_start", as_index=False)
                .agg(avg_csat_pct=("csat_pct", "mean"), avg_nps=("nps_score", "mean"))
                .sort_values("week_start")
            )
            col_a, col_b = st.columns(2)
            with col_a:
                fig, ax = plt.subplots(figsize=(5.5, 3.2))
                ax.plot(overall["week_start"], overall["avg_csat_pct"], color="#2563EB", marker="o")
                ax.set_title("Weekly CSAT %")
                ax.set_ylim(0, 100)
                ax.tick_params(axis="x", rotation=40, labelsize=8)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            with col_b:
                fig, ax = plt.subplots(figsize=(5.5, 3.2))
                ax.plot(overall["week_start"], overall["avg_nps"], color="#7C3AED", marker="o")
                ax.axhline(0, color="#64748B", linestyle="--", linewidth=1)
                ax.set_title("Weekly NPS Score")
                ax.tick_params(axis="x", rotation=40, labelsize=8)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

    # 3. COMMENT EXPLORER TAB
    with tab_explorer:
        st.subheader("Search & Inspect Responses")
        search_text = st.text_input("Search comments", placeholder="e.g., water pressure, pothole, clinic...")
        explorer_df = filtered.copy()
        if search_text.strip():
            explorer_df = explorer_df[
                explorer_df["comment"].str.contains(search_text.strip(), case=False, na=False)
                | explorer_df["short_summary"].str.contains(search_text.strip(), case=False, na=False)
            ]

        st.caption(f"Showing {len(explorer_df):,} comments")
        st.dataframe(
            explorer_df[
                ["feedback_date", "region", "category", "sentiment", "urgency", "csat_rating", "nps_score", "short_summary", "comment"]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Filtered Data (CSV)",
            data=explorer_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_feedback.csv",
            mime="text/csv",
        )

    # 4. EXECUTIVE REPORT TAB
    with tab_report:
        st.subheader("Regional 3-Bullet Takeaways")
        if st.button("Regenerate Executive Report (HTML & PDF)"):
            with st.spinner("Generating charts and regional takeaways..."):
                generate_reports(DB_PATH)
            st.success("Report refreshed!")

        if not filtered.empty:
            takeaways = generate_region_takeaways(filtered, filtered_alerts)
            cols = st.columns(2)
            for idx, (region, bullets) in enumerate(takeaways.items()):
                with cols[idx % 2]:
                    with st.container(border=True):
                        st.markdown(f"### {region}")
                        for b in bullets:
                            st.markdown(f"- {b}")

        st.divider()
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            if DEFAULT_HTML.exists():
                st.download_button(
                    "Download Executive Report (HTML)",
                    data=DEFAULT_HTML.read_text(encoding="utf-8"),
                    file_name="weekly_report.html",
                    mime="text/html",
                    use_container_width=True,
                )
        with dl_col2:
            if DEFAULT_PDF.exists():
                st.download_button(
                    "Download Executive Report (PDF)",
                    data=DEFAULT_PDF.read_bytes(),
                    file_name="weekly_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.caption("PDF export activates automatically once `fpdf2` is installed.")

    # 5. UPLOAD & LIVE TEST TAB
    with tab_upload:
        col_live, col_csv = st.columns(2)

        with col_live:
            st.subheader("Live Single-Comment Classifier")
            sample_input = st.text_area(
                "Paste any citizen or customer comment",
                value="No water supply in our lane since yesterday morning and the helpline is busy.",
                height=110,
            )
            if st.button("Classify Comment"):
                if sample_input.strip():
                    result = classify_single_comment(sample_input.strip())
                    st.json(result)
                else:
                    st.warning("Please enter a comment first.")

        with col_csv:
            st.subheader("Upload New Survey CSV")
            st.caption("Expected columns: `response_id`, `submitted_at`, `region`, `csat_rating`, `nps_score`, `comment`")
            uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
            if uploaded is not None and st.button("Run Full Pipeline on Upload"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = Path(tmp.name)

                try:
                    with st.spinner("Ingesting, classifying, detecting spikes, and refreshing report..."):
                        ingest_res = run_ingestion(tmp_path, DB_PATH)
                        ai_res = run_classification(DB_PATH)
                        anom_res = run_anomaly_detection(DB_PATH)
                        generate_reports(DB_PATH)
                    clear_all_caches()
                    st.success(
                        f"Done! {ingest_res['unique_clean_saved']} total clean rows, "
                        f"{ai_res['newly_analyzed']} newly classified, "
                        f"{anom_res['alerts_found']} anomaly alerts active."
                    )
                    st.rerun()
                finally:
                    tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
