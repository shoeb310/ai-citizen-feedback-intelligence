"""
Phase 3: Trend & Anomaly Detection Engine.

What this script does step by step:
1. Joins `clean_feedback` and `ai_analysis` from SQLite.
2. Fills in a full week-by-week grid per (region, category) so quiet weeks count as 0.
3. Computes a 4-week rolling average and standard deviation (shifted by 1 week so
   a sudden spike never distorts its own baseline).
4. Calculates z-scores for both total volume and negative feedback volume.
5. Flags unusual jumps (z >= 2.0 and at least 3 comments) and saves readable
   alert messages straight into the `anomalies` SQLite table.
"""

import pandas as pd

try:
    from src.db import DB_PATH, get_connection, init_db
except ModuleNotFoundError:
    from db import DB_PATH, get_connection, init_db


def load_joined_feedback(db_path=DB_PATH) -> pd.DataFrame:
    """Fetch cleaned feedback paired with its AI category and sentiment."""
    conn = get_connection(db_path)
    try:
        query = """
            SELECT
                c.week_start,
                c.region,
                c.feedback_date,
                a.category,
                a.sentiment,
                a.urgency
            FROM clean_feedback c
            INNER JOIN ai_analysis a ON c.row_hash = a.row_hash
        """
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()


def build_weekly_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a complete weekly time series for every (region, category) pair.
    Why this matters:
    If Ward 3 had 0 Water Supply complaints in a week, SQL GROUP BY skips that row.
    Filling missing weeks with 0 keeps rolling averages honest and accurate.
    """
    if df.empty:
        return pd.DataFrame(columns=["week_start", "region", "category", "total_volume", "negative_volume"])

    all_weeks = sorted(df["week_start"].unique())
    all_regions = sorted(df["region"].unique())
    all_categories = sorted(df["category"].unique())

    grid = pd.MultiIndex.from_product(
        [all_regions, all_categories, all_weeks],
        names=["region", "category", "week_start"],
    ).to_frame(index=False)

    df = df.copy()
    df["is_negative"] = (df["sentiment"] == "Negative").astype(int)

    counts = (
        df.groupby(["region", "category", "week_start"], as_index=False)
        .agg(
            total_volume=("category", "size"),
            negative_volume=("is_negative", "sum"),
        )
    )

    full_series = grid.merge(counts, on=["region", "category", "week_start"], how="left")
    full_series["total_volume"] = full_series["total_volume"].fillna(0).astype(int)
    full_series["negative_volume"] = full_series["negative_volume"].fillna(0).astype(int)
    return full_series.sort_values(["region", "category", "week_start"]).reset_index(drop=True)


def flag_topic_spikes(
    weekly_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    window: int = 4,
    z_threshold: float = 2.0,
    min_volume: int = 3,
) -> list[dict]:
    """
    Detect sudden jumps using a shifted rolling mean & standard deviation.
    Returns a list of plain-English anomaly dicts ready for SQLite.
    """
    alerts = []

    for (region, category), group in weekly_df.groupby(["region", "category"]):
        group = group.sort_values("week_start").reset_index(drop=True)

        # Shift by 1 week so the current week is judged strictly against prior weeks
        prior = group[metric_col].shift(1)
        rolling_mean = prior.rolling(window=window, min_periods=3).mean()
        rolling_std = prior.rolling(window=window, min_periods=3).std(ddof=0)

        for idx, row in group.iterrows():
            mean_val = rolling_mean.iloc[idx]
            std_val = rolling_std.iloc[idx]
            current_val = int(row[metric_col])

            if pd.isna(mean_val) or current_val < min_volume:
                continue

            # Guard against zero variance (e.g., past 4 weeks were all exactly 1)
            effective_std = float(std_val) if pd.notna(std_val) and std_val >= 0.5 else 0.5
            z_score = (current_val - float(mean_val)) / effective_std

            if z_score >= z_threshold and current_val > float(mean_val):
                friendly_type = "negative feedback" if metric_label == "negative_volume" else "total feedback"
                message = (
                    f"{category} {friendly_type} in {region} jumped "
                    f"{z_score:.1f}σ above its {window}-week average "
                    f"({current_val} vs {mean_val:.1f})."
                )
                alerts.append(
                    {
                        "week_start": row["week_start"],
                        "region": region,
                        "category": category,
                        "metric_type": metric_label,
                        "current_volume": current_val,
                        "rolling_mean": round(float(mean_val), 2),
                        "rolling_std": round(float(effective_std), 2),
                        "z_score": round(float(z_score), 2),
                        "message": message,
                    }
                )

    return alerts


def run_anomaly_detection(
    db_path=DB_PATH,
    window: int = 4,
    z_threshold: float = 2.0,
    min_volume: int = 3,
) -> dict:
    """Run rolling-average & z-score checks and replace the `anomalies` table."""
    init_db(db_path)
    joined_df = load_joined_feedback(db_path)
    weekly_df = build_weekly_series(joined_df)

    neg_alerts = flag_topic_spikes(
        weekly_df,
        metric_col="negative_volume",
        metric_label="negative_volume",
        window=window,
        z_threshold=z_threshold,
        min_volume=min_volume,
    )
    total_alerts = flag_topic_spikes(
        weekly_df,
        metric_col="total_volume",
        metric_label="total_volume",
        window=window,
        z_threshold=z_threshold,
        min_volume=min_volume,
    )

    all_alerts = sorted(
        neg_alerts + total_alerts,
        key=lambda a: (a["z_score"], a["current_volume"]),
        reverse=True,
    )

    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM anomalies")
        conn.executemany(
            """
            INSERT INTO anomalies
            (week_start, region, category, metric_type, current_volume,
             rolling_mean, rolling_std, z_score, message)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    a["week_start"],
                    a["region"],
                    a["category"],
                    a["metric_type"],
                    a["current_volume"],
                    a["rolling_mean"],
                    a["rolling_std"],
                    a["z_score"],
                    a["message"],
                )
                for a in all_alerts
            ],
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "weeks_evaluated": int(weekly_df["week_start"].nunique()) if not weekly_df.empty else 0,
        "alerts_found": len(all_alerts),
        "top_alerts": all_alerts[:10],
    }


if __name__ == "__main__":
    result = run_anomaly_detection()
    print("\n--- Phase 3 Anomaly Detection Summary ---")
    print(f"Weeks evaluated : {result['weeks_evaluated']}")
    print(f"Spikes flagged  : {result['alerts_found']}")
    print("\nTop flagged alerts:")
    for alert in result["top_alerts"]:
        print(f"  [{alert['week_start']}] z={alert['z_score']:>5.2f} | {alert['message']}")
