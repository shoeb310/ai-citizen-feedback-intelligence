"""
Optional Phase 6 FastAPI wrapper.

Exposes the exact same `src/` pipeline as simple REST endpoints with zero
duplicated logic. Install FastAPI first if you want to run this:
    pip install fastapi uvicorn
    uvicorn api:app --reload

Interactive docs will be available at: http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI
from pydantic import BaseModel

from src.ai_classifier import classify_single_comment
from src.db import DB_PATH, get_connection, init_db

app = FastAPI(
    title="Citizen Feedback & Trend Intelligence API",
    version="1.0.0",
)


class CommentRequest(BaseModel):
    comment: str


@app.get("/health")
def health_check() -> dict:
    """Simple liveness endpoint."""
    return {"status": "ok"}


@app.post("/analyze")
def analyze_comment(payload: CommentRequest) -> dict:
    """Classify one open-ended survey comment into category, sentiment, urgency & summary."""
    return classify_single_comment(payload.comment.strip())


@app.get("/metrics")
def get_weekly_metrics(region: str | None = None) -> list[dict]:
    """Return weekly CSAT % and NPS scores, optionally filtered by region."""
    init_db(DB_PATH)
    conn = get_connection(DB_PATH)
    try:
        if region:
            rows = conn.execute(
                "SELECT * FROM weekly_metrics WHERE region = ? ORDER BY week_start, region",
                (region,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM weekly_metrics ORDER BY week_start, region"
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


@app.get("/anomalies")
def get_anomalies(limit: int = 20) -> list[dict]:
    """Return top flagged z-score spikes sorted by severity."""
    init_db(DB_PATH)
    conn = get_connection(DB_PATH)
    try:
        rows = conn.execute(
            "SELECT * FROM anomalies ORDER BY z_score DESC, current_volume DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
