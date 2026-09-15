"""
Phase 4: Automated Charts & Executive Reporting.

What this script does step by step:
1. Reads clean feedback, AI labels, weekly metrics, and anomaly alerts from SQLite.
2. Builds 4 clean Matplotlib/Seaborn charts and encodes them as base64 so the
   HTML report is 100% self-contained (easy to email, share, or print to PDF).
3. Generates 3 crisp executive bullet takeaways per region using ONE Gemini call
   per region (`gemini-3.5-flash-lite`, or a grounded offline fallback if no key).
4. Exports `reports/weekly_report.html` (and `reports/weekly_report.pdf` if `fpdf2`
   is installed).
"""

import base64
import html
import io
import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib

# Non-interactive backend so chart generation works cleanly in scripts & servers
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

try:
    from src.db import DB_PATH, get_connection
except ModuleNotFoundError:
    from db import DB_PATH, get_connection

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
DEFAULT_HTML = REPORTS_DIR / "weekly_report.html"
DEFAULT_PDF = REPORTS_DIR / "weekly_report.pdf"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

# Clean, calm color palette for executive visuals
sns.set_theme(style="whitegrid", font_scale=0.95)
SENTIMENT_COLORS = {
    "Positive": "#2E9E6E",
    "Neutral": "#94A3B8",
    "Negative": "#DC4C4C",
}


def _fig_to_base64(fig: plt.Figure) -> str:
    """Convert a Matplotlib figure into a PNG base64 string for embedding in HTML."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _load_report_data(db_path=DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load joined feedback, weekly metrics, and anomalies from SQLite."""
    conn = get_connection(db_path)
    try:
        feedback_df = pd.read_sql_query(
            """
            SELECT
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
                a.short_summary
            FROM clean_feedback c
            INNER JOIN ai_analysis a ON c.row_hash = a.row_hash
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


def make_category_trend_chart(feedback_df: pd.DataFrame) -> str:
    """Line chart of weekly feedback volume across top categories."""
    weekly_cat = (
        feedback_df.groupby(["week_start", "category"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    pivot = weekly_cat.pivot(index="week_start", columns="category", values="count").fillna(0)

    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    for col in pivot.columns:
        ax.plot(pivot.index, pivot[col], marker="o", linewidth=2.0, markersize=4, label=col)

    ax.set_title("Weekly Feedback Volume by Category", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Week Starting")
    ax.set_ylabel("Number of Responses")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8.5)
    return _fig_to_base64(fig)


def make_sentiment_by_region_chart(feedback_df: pd.DataFrame) -> str:
    """Stacked bar chart showing Positive / Neutral / Negative share per region."""
    counts = pd.crosstab(feedback_df["region"], feedback_df["sentiment"])
    for col in ["Positive", "Neutral", "Negative"]:
        if col not in counts.columns:
            counts[col] = 0
    counts = counts[["Positive", "Neutral", "Negative"]]

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    counts.plot(
        kind="bar",
        stacked=True,
        color=[SENTIMENT_COLORS[c] for c in counts.columns],
        ax=ax,
        width=0.62,
        edgecolor="white",
    )
    ax.set_title("Sentiment Breakdown by Region", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Region / Ward")
    ax.set_ylabel("Responses")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Sentiment", frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    return _fig_to_base64(fig)


def make_nps_csat_chart(metrics_df: pd.DataFrame) -> str:
    """Dual-panel weekly NPS & CSAT trend lines averaged across regions."""
    overall = (
        metrics_df.groupby("week_start", as_index=False)
        .agg(
            avg_nps=("nps_score", "mean"),
            avg_csat_pct=("csat_pct", "mean"),
        )
        .sort_values("week_start")
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

    ax1.plot(overall["week_start"], overall["avg_csat_pct"], color="#2563EB", marker="o", linewidth=2)
    ax1.set_title("Weekly CSAT % (Rating ≥ 4)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("CSAT %")
    ax1.set_ylim(0, 100)
    ax1.tick_params(axis="x", rotation=40, labelsize=8)

    ax2.plot(overall["week_start"], overall["avg_nps"], color="#7C3AED", marker="o", linewidth=2)
    ax2.axhline(0, color="#64748B", linestyle="--", linewidth=1)
    ax2.set_title("Weekly NPS Score (-100 to +100)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("NPS")
    ax2.tick_params(axis="x", rotation=40, labelsize=8)

    fig.tight_layout()
    return _fig_to_base64(fig)


def make_top_anomaly_chart(feedback_df: pd.DataFrame, anomalies_df: pd.DataFrame) -> tuple[str, str]:
    """Highlight the single strongest negative spike against its weekly baseline."""
    if anomalies_df.empty:
        return "", ""

    top = anomalies_df.iloc[0]
    region = top["region"]
    category = top["category"]
    spike_week = top["week_start"]

    subset = feedback_df[
        (feedback_df["region"] == region)
        & (feedback_df["category"] == category)
        & (feedback_df["sentiment"] == "Negative")
    ]
    all_weeks = sorted(feedback_df["week_start"].unique())
    counts = subset.groupby("week_start").size().reindex(all_weeks, fill_value=0)

    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    ax.plot(counts.index, counts.values, color="#334155", marker="o", linewidth=2, label="Negative Volume")
    ax.axhline(float(top["rolling_mean"]), color="#2563EB", linestyle="--", linewidth=1.4, label="Prior 4-Week Avg")

    if spike_week in counts.index:
        ax.scatter(
            [spike_week],
            [counts.loc[spike_week]],
            color="#DC4C4C",
            s=110,
            zorder=5,
            label=f"Flagged Spike ({spike_week})",
        )

    ax.set_title(f"Top Anomaly Focus: {category} Negative Feedback in {region}", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Week Starting")
    ax.set_ylabel("Negative Comments")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(frameon=False)
    return _fig_to_base64(fig), str(top["message"])


def _get_gemini_client():
    """Return a Gemini client if GEMINI_API_KEY is configured, else None."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_free_gemini_api_key_here":
        return None
    try:
        from google import genai
    except ImportError:
        return None
    return genai.Client(api_key=api_key)


def _offline_bullets(region: str, region_df: pd.DataFrame, region_alerts: pd.DataFrame) -> list[str]:
    """Create 3 clear, data-backed executive bullets without calling an API."""
    total = len(region_df)
    neg_pct = (region_df["sentiment"] == "Negative").mean() * 100
    pos_pct = (region_df["sentiment"] == "Positive").mean() * 100

    csat_series = region_df["csat_rating"].dropna()
    csat_pct = (csat_series >= 4).mean() * 100 if len(csat_series) else 0.0

    neg_df = region_df[region_df["sentiment"] == "Negative"]
    if not neg_df.empty:
        top_issue = neg_df["category"].value_counts().idxmax()
        top_issue_count = int(neg_df["category"].value_counts().max())
        bullet_2 = (
            f"Top pain point is {top_issue} with {top_issue_count} negative comments; "
            f"prioritize root-cause follow-up with the local team."
        )
    else:
        bullet_2 = "No recurring negative complaint category stood out this period."

    if not region_alerts.empty:
        top_alert = region_alerts.iloc[0]
        bullet_3 = f"Watch item: {top_alert['message']}"
    else:
        bullet_3 = "Volume stayed stable across topics with no major z-score spikes."

    bullet_1 = (
        f"{region} logged {total} comments ({pos_pct:.0f}% positive, {neg_pct:.0f}% negative) "
        f"with an overall CSAT of {csat_pct:.1f}%."
    )
    return [bullet_1, bullet_2, bullet_3]


def generate_region_takeaways(feedback_df: pd.DataFrame, anomalies_df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Generate exactly 3 executive bullet takeaways per region.
    Uses ONE Gemini call per region to keep free-tier quota usage tiny.
    """
    client = _get_gemini_client()
    takeaways: dict[str, list[str]] = {}

    for region in sorted(feedback_df["region"].unique()):
        region_df = feedback_df[feedback_df["region"] == region]
        region_alerts = anomalies_df[anomalies_df["region"] == region] if not anomalies_df.empty else pd.DataFrame()

        if client is None:
            takeaways[region] = _offline_bullets(region, region_df, region_alerts)
            continue

        # Send a compact summary (not all raw rows) to keep tokens & latency small
        neg_samples = (
            region_df[region_df["sentiment"] == "Negative"]["comment"]
            .head(8)
            .tolist()
        )
        summary_context = {
            "region": region,
            "total_comments": int(len(region_df)),
            "sentiment_counts": region_df["sentiment"].value_counts().to_dict(),
            "top_negative_categories": (
                region_df[region_df["sentiment"] == "Negative"]["category"]
                .value_counts()
                .head(3)
                .to_dict()
            ),
            "top_alerts": region_alerts["message"].head(2).tolist() if not region_alerts.empty else [],
            "sample_negative_comments": neg_samples,
        }

        prompt = f"""You are writing an executive briefing for city/customer leadership.
Based ONLY on this data for {region}, return a JSON array of exactly 3 crisp, actionable bullet strings (each under 25 words).

Data:
{json.dumps(summary_context, ensure_ascii=False, indent=2)}
"""
        try:
            from google.genai import types

            resp = client.models.generate_content(
                model=DEFAULT_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            bullets = json.loads(resp.text)
            if isinstance(bullets, list) and len(bullets) >= 3:
                takeaways[region] = [str(b).strip() for b in bullets[:3]]
                continue
        except Exception:
            pass

        # Fallback gracefully if a single region call fails
        takeaways[region] = _offline_bullets(region, region_df, region_alerts)

    return takeaways


def _compute_headline_kpis(feedback_df: pd.DataFrame) -> dict[str, str]:
    """Calculate top-level KPI strings for the executive header cards."""
    total = len(feedback_df)
    csat_series = feedback_df["csat_rating"].dropna()
    csat_pct = (csat_series >= 4).mean() * 100 if len(csat_series) else 0.0

    nps_series = feedback_df["nps_group"].dropna()
    if len(nps_series):
        nps = ((nps_series == "Promoter").mean() - (nps_series == "Detractor").mean()) * 100
    else:
        nps = 0.0

    neg_pct = (feedback_df["sentiment"] == "Negative").mean() * 100 if total else 0.0
    return {
        "total": f"{total:,}",
        "csat_pct": f"{csat_pct:.1f}%",
        "nps": f"{nps:+.1f}",
        "neg_pct": f"{neg_pct:.1f}%",
    }


def build_html_report(
    kpis: dict[str, str],
    charts: dict[str, str],
    top_anomaly_msg: str,
    anomalies_df: pd.DataFrame,
    takeaways: dict[str, list[str]],
    date_range_label: str,
) -> str:
    """Render a clean, self-contained HTML executive report."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Build regional takeaway cards
    region_cards_html = ""
    for region, bullets in takeaways.items():
        li_html = "".join(f"<li>{html.escape(b)}</li>" for b in bullets)
        region_cards_html += f"""
        <div class="region-card">
            <h3>{html.escape(region)}</h3>
            <ul>{li_html}</ul>
        </div>
        """

    # Build top 8 anomaly rows
    alert_rows_html = ""
    if not anomalies_df.empty:
        for _, row in anomalies_df.head(8).iterrows():
            alert_rows_html += f"""
            <tr>
                <td>{html.escape(str(row['week_start']))}</td>
                <td>{html.escape(str(row['region']))}</td>
                <td>{html.escape(str(row['category']))}</td>
                <td><span class="badge">{float(row['z_score']):.1f}σ</span></td>
                <td>{html.escape(str(row['message']))}</td>
            </tr>
            """
    else:
        alert_rows_html = '<tr><td colspan="5">No major spikes flagged in this period.</td></tr>'

    anomaly_chart_block = ""
    if charts.get("anomaly"):
        anomaly_chart_block = f"""
        <section class="panel">
            <h2>Top Flagged Spike</h2>
            <p class="callout">{html.escape(top_anomaly_msg)}</p>
            <img src="data:image/png;base64,{charts['anomaly']}" alt="Top anomaly chart">
        </section>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Executive Feedback & Trend Report</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #F4F6F9;
    color: #1E293B;
    margin: 0;
    padding: 28px;
    line-height: 1.5;
  }}
  .container {{
    max-width: 1000px;
    margin: 0 auto;
  }}
  header {{
    background: linear-gradient(135deg, #1E3A8A, #2563EB);
    color: white;
    padding: 26px 30px;
    border-radius: 14px;
    margin-bottom: 22px;
  }}
  header h1 {{ margin: 0 0 6px; font-size: 24px; }}
  header p {{ margin: 0; opacity: 0.9; font-size: 14px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: white;
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
  }}
  .kpi .label {{ font-size: 12px; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .value {{ font-size: 26px; font-weight: 700; margin-top: 4px; color: #0F172A; }}
  .panel {{
    background: white;
    border-radius: 12px;
    padding: 22px 24px;
    margin-bottom: 20px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
  }}
  .panel h2 {{ margin-top: 0; font-size: 18px; color: #0F172A; }}
  .panel img {{ width: 100%; height: auto; border-radius: 8px; }}
  .callout {{
    background: #FEF2F2;
    border-left: 4px solid #DC4C4C;
    padding: 10px 14px;
    border-radius: 6px;
    color: #991B1B;
    font-weight: 500;
  }}
  .region-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 14px;
  }}
  .region-card {{
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 14px 16px;
    background: #F8FAFC;
  }}
  .region-card h3 {{ margin: 0 0 8px; font-size: 15px; color: #1E3A8A; }}
  .region-card ul {{ margin: 0; padding-left: 18px; font-size: 14px; }}
  .region-card li {{ margin-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #E2E8F0; }}
  th {{ background: #F8FAFC; color: #475569; font-weight: 600; }}
  .badge {{
    background: #FEE2E2;
    color: #B91C1C;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 12px;
  }}
  footer {{ text-align: center; color: #64748B; font-size: 12px; margin-top: 12px; }}
  @media (max-width: 720px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .region-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Citizen Feedback &amp; Trend Intelligence Report</h1>
    <p>Survey window: {html.escape(date_range_label)} &bull; Generated: {html.escape(generated_at)}</p>
  </header>

  <div class="kpi-grid">
    <div class="kpi"><div class="label">Total Responses</div><div class="value">{kpis['total']}</div></div>
    <div class="kpi"><div class="label">Overall CSAT</div><div class="value">{kpis['csat_pct']}</div></div>
    <div class="kpi"><div class="label">Overall NPS</div><div class="value">{kpis['nps']}</div></div>
    <div class="kpi"><div class="label">Negative Share</div><div class="value">{kpis['neg_pct']}</div></div>
  </div>

  <section class="panel">
    <h2>Regional Executive Takeaways</h2>
    <div class="region-grid">
      {region_cards_html}
    </div>
  </section>

  {anomaly_chart_block}

  <section class="panel">
    <h2>Weekly Feedback Volume by Category</h2>
    <img src="data:image/png;base64,{charts['category']}" alt="Weekly volume by category">
  </section>

  <section class="panel">
    <h2>Sentiment Breakdown by Region</h2>
    <img src="data:image/png;base64,{charts['sentiment']}" alt="Sentiment by region">
  </section>

  <section class="panel">
    <h2>Weekly CSAT &amp; NPS Trends</h2>
    <img src="data:image/png;base64,{charts['nps_csat']}" alt="Weekly CSAT and NPS">
  </section>

  <section class="panel">
    <h2>Top Flagged Anomaly Alerts</h2>
    <table>
      <thead>
        <tr>
          <th>Week</th>
          <th>Region</th>
          <th>Category</th>
          <th>Severity</th>
          <th>Alert Summary</th>
        </tr>
      </thead>
      <tbody>
        {alert_rows_html}
      </tbody>
    </table>
  </section>

  <footer>
    Generated automatically by the AI-Assisted Citizen Feedback &amp; Trend Intelligence Pipeline.
  </footer>
</div>
</body>
</html>
"""


def try_export_pdf(
    pdf_path: Path,
    kpis: dict[str, str],
    takeaways: dict[str, list[str]],
    anomalies_df: pd.DataFrame,
    date_range_label: str,
) -> bool:
    """Optionally export a concise PDF summary if `fpdf2` is installed."""
    try:
        from fpdf import FPDF
    except ImportError:
        return False

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Executive Feedback & Trend Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, f"Survey window: {date_range_label}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(
        0,
        8,
        f"Responses: {kpis['total']}   |   CSAT: {kpis['csat_pct']}   |   NPS: {kpis['nps']}   |   Negative: {kpis['neg_pct']}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Regional 3-Bullet Takeaways", new_x="LMARGIN", new_y="NEXT")
    for region, bullets in takeaways.items():
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 7, region, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9.5)
        for bullet in bullets:
            # Replace non-latin symbols (like sigma) for built-in PDF Helvetica font
            safe_text = bullet.replace("σ", " std dev").encode("latin-1", "replace").decode("latin-1")
            # Reset X to left margin so multi_cell always has full page width
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 5.5, f"- {safe_text}")
        pdf.ln(2)

    if not anomalies_df.empty:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 8, "Top Flagged Alerts", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9.5)
        for _, row in anomalies_df.head(6).iterrows():
            msg = str(row["message"]).replace("σ", " std dev").encode("latin-1", "replace").decode("latin-1")
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 5.5, f"[{row['week_start']}] {msg}")

    pdf.output(str(pdf_path))
    return True


def generate_reports(
    db_path=DB_PATH,
    html_path: Path = DEFAULT_HTML,
    pdf_path: Path = DEFAULT_PDF,
) -> dict:
    """Build charts, synthesize regional takeaways, and write HTML (+ optional PDF)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    feedback_df, metrics_df, anomalies_df = _load_report_data(db_path)

    if feedback_df.empty:
        raise ValueError("No analyzed feedback found. Run Phases 1–3 first.")

    date_range_label = f"{feedback_df['feedback_date'].min()} to {feedback_df['feedback_date'].max()}"
    kpis = _compute_headline_kpis(feedback_df)

    charts = {
        "category": make_category_trend_chart(feedback_df),
        "sentiment": make_sentiment_by_region_chart(feedback_df),
        "nps_csat": make_nps_csat_chart(metrics_df),
    }
    anomaly_img, top_anomaly_msg = make_top_anomaly_chart(feedback_df, anomalies_df)
    if anomaly_img:
        charts["anomaly"] = anomaly_img

    takeaways = generate_region_takeaways(feedback_df, anomalies_df)
    html_content = build_html_report(kpis, charts, top_anomaly_msg, anomalies_df, takeaways, date_range_label)
    html_path.write_text(html_content, encoding="utf-8")

    pdf_created = try_export_pdf(pdf_path, kpis, takeaways, anomalies_df, date_range_label)

    return {
        "html_path": str(html_path),
        "pdf_path": str(pdf_path) if pdf_created else None,
        "regions_summarized": len(takeaways),
        "date_range": date_range_label,
        "kpis": kpis,
    }


if __name__ == "__main__":
    output = generate_reports()
    print("\n--- Phase 4 Executive Report Summary ---")
    print(f"Survey window      : {output['date_range']}")
    print(f"Regions summarized : {output['regions_summarized']}")
    print(f"HTML report saved  : {output['html_path']}")
    if output["pdf_path"]:
        print(f"PDF report saved   : {output['pdf_path']}")
    else:
        print("PDF report skipped : install `fpdf2` if you also want a direct PDF export.")
