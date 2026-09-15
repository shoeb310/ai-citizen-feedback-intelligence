"""
Phase 1: Automated Ingestion, Cleaning & Baseline NPS/CSAT Metrics.

What this script does step by step:
1. Reads raw survey responses from a CSV file (defaults to data/sample_feedback.csv).
2. Hashes each row so re-running or re-uploading the same file won't create duplicates.
3. Cleans messy comments, timestamps, and inconsistent ward/region labels.
4. Labels each NPS score (Promoter / Passive / Detractor) and CSAT satisfaction flag.
5. Saves raw + clean rows and weekly regional NPS/CSAT metrics into SQLite.
"""

import hashlib
import re
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

try:
    from src.db import DB_PATH, get_connection, init_db
except ModuleNotFoundError:
    # Lets you run `python src/ingest_clean.py` directly from the project root
    from db import DB_PATH, get_connection, init_db

DEFAULT_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_feedback.csv"


def make_row_hash(submitted_at: str, region: str, comment: str) -> str:
    """Create a repeatable fingerprint for a response to catch exact duplicates."""
    key = f"{submitted_at}|{region}|{comment}".strip().lower()
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def clean_comment(text: object) -> str:
    """Trim extra whitespace and collapse double spaces without changing the meaning."""
    if pd.isna(text):
        return ""
    cleaned = str(text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def clean_location_tag(raw_region: object) -> str:
    """
    Standardize messy ward labels like 'ward 3 ', 'W-03', or 'w3' -> 'Ward 3'.
    If a location doesn't match a ward number, title-case it nicely.
    """
    if pd.isna(raw_region) or not str(raw_region).strip():
        return "Unknown"

    text = str(raw_region).strip().lower()

    # Pull out a ward number if the string looks like "w-03", "ward3", "ward 3", etc.
    match = re.search(r"^(?:ward|w)[\s\-_]*0*(\d+)$", text)
    if match:
        return f"Ward {int(match.group(1))}"

    return str(raw_region).strip().title()


def parse_messy_date(raw_date: object) -> datetime | None:
    """Try common survey date formats so mixed exports parse cleanly."""
    if pd.isna(raw_date) or not str(raw_date).strip():
        return None

    value = str(raw_date).strip()
    date_formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%m-%d-%Y",
        "%d-%m-%Y",
    ]
    for fmt in date_formats:
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue

    # Fallback: let pandas take one careful guess
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.to_pydatetime()


def week_start_iso(dt: datetime) -> str:
    """Return the Monday date (YYYY-MM-DD) for the week this feedback arrived."""
    monday = dt - timedelta(days=dt.weekday())
    return monday.strftime("%Y-%m-%d")


def classify_nps(score: object) -> str | None:
    """Standard NPS buckets: 9-10 Promoter, 7-8 Passive, 0-6 Detractor."""
    if pd.isna(score):
        return None
    val = float(score)
    if val >= 9:
        return "Promoter"
    if val >= 7:
        return "Passive"
    return "Detractor"


def compute_weekly_metrics(clean_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate baseline CSAT % and NPS score by week and region.
    - CSAT % = share of rated responses with CSAT >= 4
    - NPS    = (% Promoters - % Detractors), ranging from -100 to +100
    """
    rows = []
    grouped = clean_df.groupby(["week_start", "region"], sort=True)

    for (week_start, region), group in grouped:
        csat_series = group["csat_rating"].dropna()
        nps_series = group["nps_group"].dropna()

        avg_csat = round(float(csat_series.mean()), 2) if len(csat_series) else None
        csat_pct = round(float((csat_series >= 4).mean() * 100), 1) if len(csat_series) else None

        if len(nps_series):
            promoters_pct = (nps_series == "Promoter").mean() * 100
            detractors_pct = (nps_series == "Detractor").mean() * 100
            nps_score = round(float(promoters_pct - detractors_pct), 1)
        else:
            nps_score = None

        rows.append(
            {
                "week_start": week_start,
                "region": region,
                "response_count": int(len(group)),
                "avg_csat": avg_csat,
                "csat_pct": csat_pct,
                "nps_score": nps_score,
            }
        )

    return pd.DataFrame(rows)


def run_ingestion(csv_path: Path = DEFAULT_CSV, db_path: Path = DB_PATH) -> dict:
    """Load CSV, clean it, save raw + clean data + weekly metrics to SQLite."""
    init_db(db_path)

    raw_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    total_raw_rows = len(raw_df)

    # Build a stable hash per row so re-running is safe and idempotent
    raw_df["row_hash"] = raw_df.apply(
        lambda r: make_row_hash(r.get("submitted_at", ""), r.get("region", ""), r.get("comment", "")),
        axis=1,
    )

    conn = get_connection(db_path)
    try:
        # 1. Store raw rows (INSERT OR IGNORE skips duplicates automatically)
        raw_records = [
            (
                r["row_hash"],
                r.get("response_id", ""),
                r.get("submitted_at", ""),
                r.get("region", ""),
                r.get("csat_rating", ""),
                r.get("nps_score", ""),
                r.get("comment", ""),
            )
            for _, r in raw_df.iterrows()
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO raw_feedback
            (row_hash, response_id, submitted_at, region, csat_rating, nps_score, comment)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            raw_records,
        )

        # 2. Clean rows for analysis
        cleaned_rows = []
        skipped_blank = 0
        skipped_bad_date = 0

        for _, r in raw_df.drop_duplicates(subset=["row_hash"]).iterrows():
            comment = clean_comment(r.get("comment", ""))
            if not comment:
                skipped_blank += 1
                continue

            parsed_dt = parse_messy_date(r.get("submitted_at", ""))
            if parsed_dt is None:
                skipped_bad_date += 1
                continue

            csat = pd.to_numeric(r.get("csat_rating", ""), errors="coerce")
            nps = pd.to_numeric(r.get("nps_score", ""), errors="coerce")

            # Keep ratings inside their valid survey scales
            csat_val = float(csat) if pd.notna(csat) and 1 <= float(csat) <= 5 else None
            nps_val = float(nps) if pd.notna(nps) and 0 <= float(nps) <= 10 else None
            csat_satisfied = int(csat_val >= 4) if csat_val is not None else None

            cleaned_rows.append(
                {
                    "row_hash": r["row_hash"],
                    "response_id": r.get("response_id", ""),
                    "feedback_date": parsed_dt.strftime("%Y-%m-%d"),
                    "week_start": week_start_iso(parsed_dt),
                    "region": clean_location_tag(r.get("region", "")),
                    "csat_rating": csat_val,
                    "nps_score": nps_val,
                    "nps_group": classify_nps(nps_val),
                    "csat_satisfied": csat_satisfied,
                    "comment": comment,
                }
            )

        clean_records = [
            (
                c["row_hash"],
                c["response_id"],
                c["feedback_date"],
                c["week_start"],
                c["region"],
                c["csat_rating"],
                c["nps_score"],
                c["nps_group"],
                c["csat_satisfied"],
                c["comment"],
            )
            for c in cleaned_rows
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO clean_feedback
            (row_hash, response_id, feedback_date, week_start, region,
             csat_rating, nps_score, nps_group, csat_satisfied, comment)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            clean_records,
        )

        # 3. Recompute weekly baseline metrics from everything stored in clean_feedback
        all_clean_df = pd.read_sql_query("SELECT * FROM clean_feedback", conn)
        metrics_df = compute_weekly_metrics(all_clean_df)

        conn.execute("DELETE FROM weekly_metrics")
        metrics_records = [
            (
                m["week_start"],
                m["region"],
                m["response_count"],
                m["avg_csat"],
                m["csat_pct"],
                m["nps_score"],
            )
            for _, m in metrics_df.iterrows()
        ]
        conn.executemany(
            """
            INSERT INTO weekly_metrics
            (week_start, region, response_count, avg_csat, csat_pct, nps_score)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            metrics_records,
        )

        conn.commit()
    finally:
        conn.close()

    return {
        "raw_rows_in_csv": total_raw_rows,
        "unique_clean_saved": len(all_clean_df),
        "skipped_blank_comments": skipped_blank,
        "skipped_invalid_dates": skipped_bad_date,
        "weekly_metric_rows": len(metrics_df),
        "metrics_preview": metrics_df.sort_values(["week_start", "region"]).tail(8),
    }


if __name__ == "__main__":
    summary = run_ingestion()
    print("\n--- Phase 1 Ingestion Summary ---")
    print(f"Raw CSV rows read      : {summary['raw_rows_in_csv']}")
    print(f"Clean rows in database : {summary['unique_clean_saved']}")
    print(f"Skipped blank comments : {summary['skipped_blank_comments']}")
    print(f"Skipped invalid dates  : {summary['skipped_invalid_dates']}")
    print(f"Weekly metric rows     : {summary['weekly_metric_rows']}")
    print("\nLatest weekly NPS & CSAT by region:")
    print(summary["metrics_preview"].to_string(index=False))
