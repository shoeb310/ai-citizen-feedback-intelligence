"""
Generates a realistic, slightly messy starter survey CSV for testing the pipeline.

Why we do this:
Real survey exports always have weird date formats, inconsistent ward names,
blank cells, and duplicate rows. Having messy sample data lets us prove our
cleaning pipeline works before plugging in real data.

We also inject a deliberate spike of "Water Supply" complaints in Ward 3 during
the latest two weeks so Phase 3's anomaly detector has a real issue to catch.
"""

import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

# Keep the seed fixed so everyone gets the same repeatable dataset
random.seed(42)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_CSV = DATA_DIR / "sample_feedback.csv"

# Intentionally messy location labels that all mean one of 4 real wards
MESSY_LOCATIONS = {
    "Ward 1": ["Ward 1", "ward 1", "W-01", "Ward 1 ", "w1"],
    "Ward 2": ["Ward 2", "ward 2", "W-02", "WARD 2", "w2"],
    "Ward 3": ["Ward 3", "ward 3", "W-03", "Ward 3 ", "w3"],
    "Ward 4": ["Ward 4", "ward 4", "W-04", "ward-4", "W4"],
}

# Realistic citizen comments grouped by topic and tone
SAMPLE_COMMENTS = {
    "Water Supply": {
        "neg": [
            "No water supply in the morning for the last two days.",
            "Water pressure is way too low on our street.",
            "Tap water looked muddy and smelled strange today.",
            "Pipeline leakage near the main junction is wasting water.",
            "Still waiting for the water tanker we requested yesterday.",
        ],
        "pos": [
            "Morning water supply has been right on time all week.",
            "Glad the leaking pipe near the park was finally fixed.",
        ],
    },
    "Roads": {
        "neg": [
            "Huge potholes near the bus stop make driving dangerous.",
            "Street lights are broken along the market road.",
            "Road repair work was left half-done and blocks traffic.",
        ],
        "pos": [
            "The freshly paved road near the school is really smooth.",
            "New crosswalk markings make morning walks much safer.",
        ],
    },
    "Healthcare": {
        "neg": [
            "Long waiting line at the local clinic just to get checked.",
            "Basic medicines were out of stock at the health center.",
            "Evening clinic hours should be extended for working families.",
        ],
        "pos": [
            "Nurses at the clinic were super polite and helpful today.",
            "Free checkup camp was well organized and quick.",
        ],
    },
    "Sanitation": {
        "neg": [
            "Garbage truck skipped our lane for three days straight.",
            "Open drain near the corner needs urgent cleaning.",
            "Public bins are overflowing near the vegetable market.",
        ],
        "pos": [
            "Daily garbage collection has improved a lot this month.",
            "Streets around the plaza look much cleaner lately.",
        ],
    },
    "Pricing": {
        "neg": [
            "Monthly utility charges jumped suddenly without notice.",
            "Service fee feels too high for the quality we are getting.",
        ],
        "pos": [
            "Online bill payment discount is a nice small saving.",
            "Fees are fair compared to what neighboring towns pay.",
        ],
    },
    "Customer Service": {
        "neg": [
            "Nobody answered the helpline after calling four times.",
            "My complaint ticket was closed without solving the issue.",
        ],
        "pos": [
            "Helpdesk agent followed up politely and solved my ticket.",
            "Fast response on the feedback portal, appreciate the team.",
        ],
    },
}


def format_messy_date(dt: datetime) -> str:
    """Return a date in one of a few common messy formats."""
    formats = [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%Y-%m-%d %H:%M",
        "%m-%d-%Y",
    ]
    return dt.strftime(random.choice(formats))


def rating_for_tone(tone: str) -> tuple[int, int]:
    """
    Create realistic paired ratings:
    - csat_rating: 1 to 5
    - nps_score: 0 to 10
    """
    if tone == "pos":
        return random.randint(4, 5), random.randint(8, 10)
    if tone == "neg":
        return random.randint(1, 2), random.randint(0, 5)
    # neutral
    return 3, random.randint(6, 7)


def build_row(response_date: datetime, ward: str, topic: str, tone: str, row_num: int) -> dict:
    """Assemble one raw survey row with natural imperfections."""
    pool = SAMPLE_COMMENTS[topic]
    if tone == "neg":
        comment = random.choice(pool["neg"])
    elif tone == "pos":
        comment = random.choice(pool["pos"])
    else:
        # Neutral comments mix mild praise and mild feedback
        comment = random.choice(
            [
                f"{topic} is okay overall, though there is room to improve.",
                f"Average experience with {topic.lower()} this week.",
                f"No major issues with {topic.lower()}, just a normal week.",
            ]
        )

    # Occasionally add messy leading/trailing spaces
    if random.random() < 0.25:
        comment = f"  {comment}   "

    csat, nps = rating_for_tone(tone)

    # Leave a small slice of ratings blank, just like real forms
    csat_val = "" if random.random() < 0.04 else csat
    nps_val = "" if random.random() < 0.04 else nps

    return {
        "response_id": f"RESP-{row_num:04d}",
        "submitted_at": format_messy_date(response_date),
        "region": random.choice(MESSY_LOCATIONS[ward]),
        "csat_rating": csat_val,
        "nps_score": nps_val,
        "comment": comment,
    }


def generate_dataset(total_base_rows: int = 440) -> None:
    """Generate 12 weeks of survey data plus an intentional Ward 3 water spike."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Fixed 12-week window inside late 2025 so every timestamp stays in 2025
    end_date = datetime(2025, 12, 28)
    start_date = end_date - timedelta(days=83)  # 12 full weeks (Oct–Dec 2025)

    wards = list(MESSY_LOCATIONS.keys())
    topics = list(SAMPLE_COMMENTS.keys())
    rows = []

    # 1. Baseline steady feedback across 12 weeks
    for i in range(1, total_base_rows + 1):
        day_offset = random.randint(0, 83)
        dt = start_date + timedelta(days=day_offset, hours=random.randint(8, 20), minutes=random.randint(0, 59))
        ward = random.choice(wards)
        topic = random.choice(topics)
        tone = random.choices(["pos", "neu", "neg"], weights=[0.42, 0.23, 0.35])[0]
        rows.append(build_row(dt, ward, topic, tone, i))

    # 2. Deliberate spike: sudden Water Supply complaints in Ward 3 during week 11 & 12
    spike_start = end_date - timedelta(days=10)
    next_id = total_base_rows + 1
    for _ in range(38):
        dt = spike_start + timedelta(days=random.randint(0, 10), hours=random.randint(7, 21))
        rows.append(build_row(dt, "Ward 3", "Water Supply", "neg", next_id))
        next_id += 1

    # 3. Sprinkle in a few realistic data glitches (duplicates + blank comments)
    for dup in random.sample(rows[:100], 8):
        rows.append(dict(dup))

    for blank_idx in range(5):
        rows.append(
            {
                "response_id": f"RESP-BLANK-{blank_idx}",
                "submitted_at": format_messy_date(end_date - timedelta(days=blank_idx)),
                "region": random.choice(MESSY_LOCATIONS["Ward 2"]),
                "csat_rating": 4,
                "nps_score": 8,
                "comment": "   ",
            }
        )

    random.shuffle(rows)

    fieldnames = ["response_id", "submitted_at", "region", "csat_rating", "nps_score", "comment"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Created {OUTPUT_CSV} with {len(rows)} raw rows (including duplicates & blanks).")


if __name__ == "__main__":
    generate_dataset()
