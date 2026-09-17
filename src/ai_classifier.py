"""
Phase 2: AI Prompt-Engineering & Structured Classification Pipeline.

What this script does step by step:
1. Finds rows in `clean_feedback` that have NOT been analyzed yet (saves API quota!).
2. Sends comments in small batches to Google Gemini (free tier) using a structured
   prompt that returns strict JSON: category, sentiment, urgency, and a short summary.
3. Validates every field against our fixed taxonomy so charts stay neat and consistent.
4. Saves the results straight into the `ai_analysis` SQLite table.

No API key yet?
No problem! If `GEMINI_API_KEY` is not set (or `google-genai` is not installed),
the script falls back to a simple rule-based classifier and tags those rows with
`model_used = "offline-fallback"` so you can still test Phases 3, 4, and 5 immediately.
"""

import json
import os
import re
import time
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # Still works if someone exports GEMINI_API_KEY directly in their shell
    pass

try:
    from src.db import DB_PATH, get_connection, init_db
except ModuleNotFoundError:
    from db import DB_PATH, get_connection, init_db

# Fixed lists keep categories and sentiments consistent across all charts & alerts
ALLOWED_CATEGORIES = [
    "Water Supply",
    "Roads",
    "Healthcare",
    "Sanitation",
    "Pricing",
    "Customer Service",
    "Other",
]
ALLOWED_SENTIMENTS = ["Positive", "Neutral", "Negative"]
ALLOWED_URGENCY = ["Low", "Medium", "High"]

# Uses Gemini 3.5 Flash-Lite by default; override via GEMINI_MODEL in .env anytime
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

# Simple keyword rules used ONLY when no Gemini API key is configured
CATEGORY_KEYWORDS = {
    "Water Supply": ["water", "tap", "pipe", "pipeline", "tanker", "pressure", "leakage"],
    "Roads": ["road", "pothole", "street light", "crosswalk", "traffic", "paved"],
    "Healthcare": ["clinic", "health", "medicine", "nurse", "doctor", "checkup", "hospital"],
    "Sanitation": ["garbage", "drain", "bin", "trash", "clean", "sanitation", "waste"],
    "Pricing": ["fee", "charge", "price", "pricing", "bill", "cost", "discount", "expensive"],
    "Customer Service": ["helpline", "helpdesk", "ticket", "support", "agent", "response", "service"],
}

NEGATIVE_HINTS = [
    "no water", "too low", "muddy", "smelled", "leakage", "waiting", "pothole",
    "broken", "half-done", "blocks", "out of stock", "extended", "skipped",
    "urgent", "overflowing", "jumped", "too high", "nobody answered", "closed without",
    "dangerous", "issue", "problem",
]
POSITIVE_HINTS = [
    "on time", "fixed", "smooth", "safer", "polite", "helpful", "well organized",
    "improved", "cleaner", "saving", "fair", "appreciate", "fast response", "glad",
]
HIGH_URGENCY_HINTS = [
    "no water", "muddy", "urgent", "dangerous", "leakage", "out of stock",
    "three days", "two days", "four times", "closed without", "overflowing",
]


def _get_gemini_client():
    """Return a configured Gemini client if a real API key is available, else None."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_free_gemini_api_key_here":
        return None

    try:
        from google import genai
    except ImportError:
        return None

    return genai.Client(api_key=api_key)


def _normalize_result(raw: dict[str, Any], original_comment: str) -> dict[str, str]:
    """Ensure AI output always sticks to our allowed labels and clean strings."""
    category = str(raw.get("category", "Other")).strip()
    if category not in ALLOWED_CATEGORIES:
        category = "Other"

    sentiment = str(raw.get("sentiment", "Neutral")).strip().title()
    if sentiment not in ALLOWED_SENTIMENTS:
        sentiment = "Neutral"

    urgency = str(raw.get("urgency", "Low")).strip().title()
    if urgency not in ALLOWED_URGENCY:
        urgency = "Low"

    summary = str(raw.get("summary", "")).strip()
    if not summary:
        # Use a short trimmed preview if the model left summary blank
        summary = original_comment[:90].strip()

    return {
        "category": category,
        "sentiment": sentiment,
        "urgency": urgency,
        "summary": summary,
    }


def _offline_classify(comment: str) -> dict[str, str]:
    """Lightweight rule-based fallback so the pipeline runs even without an API key."""
    text = comment.lower()

    # 1. Pick the first category with matching keywords
    category = "Other"
    for candidate, words in CATEGORY_KEYWORDS.items():
        if any(word in text for word in words):
            category = candidate
            break

    # 2. Score sentiment polarity using simple phrase hints
    neg_hits = sum(1 for phrase in NEGATIVE_HINTS if phrase in text)
    pos_hits = sum(1 for phrase in POSITIVE_HINTS if phrase in text)

    if neg_hits > pos_hits:
        sentiment = "Negative"
    elif pos_hits > neg_hits:
        sentiment = "Positive"
    else:
        sentiment = "Neutral"

    # 3. Estimate urgency for negative complaints
    if sentiment == "Negative" and any(phrase in text for phrase in HIGH_URGENCY_HINTS):
        urgency = "High"
    elif sentiment == "Negative":
        urgency = "Medium"
    else:
        urgency = "Low"

    # Keep the summary crisp and readable
    summary = re.sub(r"\s+", " ", comment).strip()
    if len(summary) > 90:
        summary = summary[:87].rstrip() + "..."

    return {
        "category": category,
        "sentiment": sentiment,
        "urgency": urgency,
        "summary": summary,
    }


def _build_batch_prompt(items: list[dict[str, str]]) -> str:
    """
    Build a clear, structured prompt for a batch of comments.
    Batching multiple comments per call dramatically reduces free-tier API calls.
    """
    categories_str = ", ".join(ALLOWED_CATEGORIES)
    payload = json.dumps(items, ensure_ascii=False, indent=2)

    return f"""You are a civic and consumer feedback analyst.
Classify every survey comment below into clean JSON.

Allowed categories (pick the single best match):
{categories_str}

Allowed sentiment values: Positive, Neutral, Negative
Allowed urgency values: Low, Medium, High
- Use "High" for safety hazards, missing essential services (water, medicine), or multi-day outages.
- Use "Medium" for normal complaints needing follow-up.
- Use "Low" for positive or neutral remarks.

Return ONLY a JSON array where each element has:
{{
  "row_hash": "<copy exactly from input>",
  "category": "<one allowed category>",
  "sentiment": "<Positive | Neutral | Negative>",
  "urgency": "<Low | Medium | High>",
  "summary": "<one short plain-English sentence under 15 words>"
}}

Comments to classify:
{payload}
"""


def _classify_batch_gemini(client, batch: list[dict[str, str]], model_name: str = DEFAULT_MODEL) -> dict[str, dict[str, str]]:
    """Send one batch of comments to Gemini and return a map of row_hash -> parsed JSON."""
    from google.genai import types

    prompt = _build_batch_prompt(batch)

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    data = json.loads(response.text)
    comment_lookup = {item["row_hash"]: item["comment"] for item in batch}
    results = {}

    if isinstance(data, list):
        for entry in data:
            rh = entry.get("row_hash")
            if rh in comment_lookup:
                results[rh] = _normalize_result(entry, comment_lookup[rh])

    return results


def classify_single_comment(comment: str, model_name: str = DEFAULT_MODEL) -> dict[str, str]:
    """
    Helper for live testing inside the Streamlit dashboard (Phase 5).
    Uses Gemini when configured, or falls back gracefully otherwise.
    """
    client = _get_gemini_client()
    if client is not None:
        try:
            batch = [{"row_hash": "live", "comment": comment}]
            result_map = _classify_batch_gemini(client, batch, model_name=model_name)
            if "live" in result_map:
                output = result_map["live"]
                output["model_used"] = model_name
                return output
        except Exception:
            pass

    output = _offline_classify(comment)
    output["model_used"] = "offline-fallback"
    return output


def run_classification(
    db_path=DB_PATH,
    batch_size: int = 20,
    sleep_seconds: float = 1.5,
    max_rows: int | None = None,
    model_name: str = DEFAULT_MODEL,
    force_offline: bool = False,
) -> dict[str, Any]:
    """
    Classify any unanalyzed rows in `clean_feedback` and store them in `ai_analysis`.
    Safe to re-run anytime — already-processed rows are skipped automatically.
    """
    init_db(db_path)
    conn = get_connection(db_path)

    try:
        query = """
            SELECT c.row_hash, c.comment
            FROM clean_feedback c
            LEFT JOIN ai_analysis a ON c.row_hash = a.row_hash
            WHERE a.row_hash IS NULL
            ORDER BY c.feedback_date ASC
        """
        pending_rows = [dict(row) for row in conn.execute(query).fetchall()]
        if max_rows is not None:
            pending_rows = pending_rows[:max_rows]

        if not pending_rows:
            return {
                "newly_analyzed": 0,
                "model_used": "none (already up to date)",
                "category_counts": _fetch_counts(conn, "category"),
                "sentiment_counts": _fetch_counts(conn, "sentiment"),
            }

        client = None if force_offline else _get_gemini_client()
        used_model = model_name if client is not None else "offline-fallback"
        records_to_save = []

        if client is not None:
            print(f"Using Gemini ({model_name}) to classify {len(pending_rows)} comments in batches of {batch_size}...")
            for i in range(0, len(pending_rows), batch_size):
                batch = pending_rows[i : i + batch_size]
                batch_results = {}

                # Simple retry loop to handle occasional free-tier rate limits
                for attempt in range(3):
                    try:
                        batch_results = _classify_batch_gemini(client, batch, model_name=model_name)
                        break
                    except Exception as exc:
                        wait = 3 * (attempt + 1)
                        print(f"  Batch retry {attempt + 1}/3 after error: {exc} (waiting {wait}s)")
                        time.sleep(wait)

                for item in batch:
                    rh = item["row_hash"]
                    if rh in batch_results:
                        res = batch_results[rh]
                        model_tag = model_name
                    else:
                        # If a single row was missed by the LLM, fill it safely via fallback
                        res = _offline_classify(item["comment"])
                        model_tag = "offline-fallback"

                    records_to_save.append(
                        (rh, res["category"], res["sentiment"], res["urgency"], res["summary"], model_tag)
                    )

                # Brief pause between batches to stay friendly with free-tier RPM limits
                if i + batch_size < len(pending_rows):
                    time.sleep(sleep_seconds)
        else:
            print(f"No GEMINI_API_KEY detected — using offline fallback for {len(pending_rows)} comments.")
            for item in pending_rows:
                res = _offline_classify(item["comment"])
                records_to_save.append(
                    (
                        item["row_hash"],
                        res["category"],
                        res["sentiment"],
                        res["urgency"],
                        res["summary"],
                        "offline-fallback",
                    )
                )

        conn.executemany(
            """
            INSERT OR REPLACE INTO ai_analysis
            (row_hash, category, sentiment, urgency, short_summary, model_used)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            records_to_save,
        )
        conn.commit()

        return {
            "newly_analyzed": len(records_to_save),
            "model_used": used_model,
            "category_counts": _fetch_counts(conn, "category"),
            "sentiment_counts": _fetch_counts(conn, "sentiment"),
        }
    finally:
        conn.close()


def _fetch_counts(conn, column: str) -> dict[str, int]:
    """Quick helper to print clean category/sentiment summaries."""
    rows = conn.execute(
        f"SELECT {column}, COUNT(*) AS cnt FROM ai_analysis GROUP BY {column} ORDER BY cnt DESC"
    ).fetchall()
    return {row[column]: row["cnt"] for row in rows}


if __name__ == "__main__":
    summary = run_classification()
    print("\n--- Phase 2 AI Classification Summary ---")
    print(f"Newly analyzed rows : {summary['newly_analyzed']}")
    print(f"Engine used         : {summary['model_used']}")
    print("\nCategory breakdown:")
    for cat, count in summary["category_counts"].items():
        print(f"  {cat:<18}: {count}")
    print("\nSentiment breakdown:")
    for sent, count in summary["sentiment_counts"].items():
        print(f"  {sent:<18}: {count}")
