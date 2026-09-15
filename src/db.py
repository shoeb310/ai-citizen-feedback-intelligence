"""
Simple SQLite helper for the whole pipeline.

Why SQLite?
It comes built right into Python, needs zero server setup, and stores everything
in one portable file (`data/feedback.db`) that's easy to back up or inspect.
"""

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "feedback.db"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a connection to the SQLite database (creating the folder if needed)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    # Return rows like dictionaries so column access stays readable
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create all tables we need across Phases 1 through 4 if they don't exist yet."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()

        # 1. Exact copy of raw uploaded feedback (hash avoids saving duplicates twice)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_feedback (
                row_hash TEXT PRIMARY KEY,
                response_id TEXT,
                submitted_at TEXT,
                region TEXT,
                csat_rating TEXT,
                nps_score TEXT,
                comment TEXT,
                ingested_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # 2. Cleaned, standardized records ready for AI analysis & dashboards
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS clean_feedback (
                row_hash TEXT PRIMARY KEY,
                response_id TEXT,
                feedback_date TEXT,
                week_start TEXT,
                region TEXT,
                csat_rating REAL,
                nps_score REAL,
                nps_group TEXT,
                csat_satisfied INTEGER,
                comment TEXT,
                FOREIGN KEY (row_hash) REFERENCES raw_feedback(row_hash)
            )
            """
        )

        # 3. AI-extracted themes & sentiment (populated in Phase 2)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_analysis (
                row_hash TEXT PRIMARY KEY,
                category TEXT,
                sentiment TEXT,
                urgency TEXT,
                short_summary TEXT,
                model_used TEXT,
                analyzed_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (row_hash) REFERENCES clean_feedback(row_hash)
            )
            """
        )

        # 4. Precomputed weekly NPS & CSAT baseline metrics per region
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS weekly_metrics (
                week_start TEXT,
                region TEXT,
                response_count INTEGER,
                avg_csat REAL,
                csat_pct REAL,
                nps_score REAL,
                PRIMARY KEY (week_start, region)
            )
            """
        )

        # 5. Flagged volume spikes / anomalies (populated in Phase 3)
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS anomalies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                week_start TEXT,
                region TEXT,
                category TEXT,
                metric_type TEXT,
                current_volume INTEGER,
                rolling_mean REAL,
                rolling_std REAL,
                z_score REAL,
                message TEXT,
                detected_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DB_PATH}")
