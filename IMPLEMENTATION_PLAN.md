# Implementation Plan: AI-Assisted Citizen Feedback & Consumer Trend Intelligence Pipeline

A beginner-friendly, **100% free-tier**, phased plan to build an automated pipeline that turns messy open-ended survey comments and numerical ratings into categorized themes, sentiment scores, anomaly alerts, and executive reports.

---

## 1. Free Tech Stack (Zero Cost)

| Layer | Free Tool / Service | Why It Fits |
| :--- | :--- | :--- |
| **Language & Data** | Python 3.10+, `pandas`, `numpy` | Standard, readable, great for cleaning, rolling averages & z-scores |
| **Database** | `SQLite` (built into Python) | Zero setup, single `feedback.db` file (easy to inspect locally) |
| **LLM API** | **Google Gemini API (Free Tier)** via Google AI Studio | Free key, fast, native structured JSON output |
| **Offline / No-Key Fallback** | Keyword fallback (or local Hugging Face `transformers`) | Lets the app run smoothly for demos even without quota |
| **Charts** | `matplotlib`, `seaborn` | Clean publication-style charts for reports and dashboard |
| **Report Export** | Self-contained HTML + optional `fpdf2` (pure Python PDF) | Avoids heavy OS installs like GTK/WeasyPrint |
| **Dashboard UI** | `Streamlit` (+ optional `FastAPI` REST API) | Turns Python scripts into a clean interactive web app fast |
| **Deployment** | **Streamlit Community Cloud** + GitHub | 100% free hosting with auto-redeploy on push |
| **Automation** | GitHub Actions (free cron) or Windows Task Scheduler | Scheduled weekly ingestion, analysis, and reporting |

---

## 2. Project Structure

Each file has **one clear responsibility**, keeping the code readable and easy to debug:

```text
feedback-pipeline/
├── data/
│   ├── sample_feedback.csv       # Starter synthetic dataset (realistic messy comments)
│   └── feedback.db               # SQLite database (auto-created)
├── reports/
│   └── weekly_report.html        # Auto-generated shareable executive report
├── src/
│   ├── generate_sample_data.py   # Creates realistic messy survey responses + spike
│   ├── db.py                     # SQLite schema & simple read/write helpers
│   ├── ingest_clean.py           # Phase 1: cleaning + NPS/CSAT calculation
│   ├── ai_classifier.py          # Phase 2: Gemini prompt -> clean JSON
│   ├── trend_detector.py         # Phase 3: rolling averages + z-score alerts
│   └── report_generator.py       # Phase 4: charts + 3-bullet summaries + export
├── app.py                        # Phase 5: Interactive Streamlit dashboard
├── api.py                        # Optional: Lightweight FastAPI wrapper
├── requirements.txt              # Python dependencies
├── .env.example                  # Template for GEMINI_API_KEY
├── .gitignore                    # Keeps .env and local temp files out of Git
└── README.md                     # Plain-English setup & run instructions
```

### Code Style & Readability Guidelines
- Write **short, single-purpose functions** with clear names (e.g., `clean_location_tag()`, `flag_topic_spikes()`).
- Use **humanized, plain-English comments** explaining *why* a step is done (e.g., `# Normalize messy ward names like "w-03" or "Ward 3 " so grouping stays accurate`).
- Keep **secrets safe** in `.env` (never hardcode API keys in Python files).
- **Cache AI results in SQLite** so rows that are already analyzed are skipped on future runs (saves free-tier API quota).

---

## 3. Phased Implementation Plan

### Phase 0 — Setup & Free API Access
**Goal:** Get a clean workspace ready in under 15 minutes.

- [ ] Create and activate a Python virtual environment (`.venv`).
- [ ] Add `requirements.txt` with core free packages:
  - `pandas`, `numpy`, `matplotlib`, `seaborn`
  - `streamlit`, `google-genai`, `python-dotenv`, `fpdf2`
- [ ] Get a free API key from Google AI Studio and place it in `.env` (`GEMINI_API_KEY=...`).
- [ ] Add `.env.example` and `.gitignore` (ignoring `.env`, `.venv/`, `__pycache__/`).
- [ ] Add a short `README.md` with setup commands.

**Done when:** `python -c "import pandas, seaborn, streamlit, google.genai"` exits with no errors.

---

### Phase 1 — Automated Ingestion, Cleaning & SQLite Storage
**Goal:** Turn raw, messy survey data into clean, reliable tables and baseline metrics.

- [ ] Build `src/generate_sample_data.py` to generate ~500 realistic survey records over 12 weeks:
  - Mixed date formats (e.g., `2026-10-05`, `05/10/2026`)
  - Inconsistent location tags (e.g., `"ward 3"`, `"W-03"`, `"Ward 3 "`)
  - Real-feeling open-ended comments, blank ratings, and a few duplicates
  - One deliberate complaint spike (e.g., `"Water Supply"` in `"Ward 3"`) so Phase 3 has a real anomaly to catch
- [ ] Build `src/db.py` to initialize SQLite tables:
  - `raw_feedback`: original records + unique hash ID (prevents duplicate inserts)
  - `clean_feedback`: standardized date, week start, normalized region/ward, cleaned comment, numeric rating, `nps_group` (`Promoter` / `Passive` / `Detractor`), `csat_satisfied` flag
  - `ai_analysis`: `feedback_id`, `category`, `sentiment`, `urgency`, `short_summary`, `model_used`
  - `weekly_metrics`: aggregated counts, avg rating, CSAT %, NPS by region & week
  - `anomalies`: flagged spikes with z-score and plain-English explanation
- [ ] Build `src/ingest_clean.py`:
  - Trim whitespace, collapse double spaces, drop empty comments, deduplicate
  - Standardize timestamps to ISO format (`YYYY-MM-DD`) and assign ISO week
  - Normalize region/ward labels with a clean lookup helper
  - Compute baseline **NPS** (`% Promoters - % Detractors`) and **CSAT** (`% rating >= 4`) by region and week

**Done when:** Running `python src/ingest_clean.py` builds `data/feedback.db` and prints clean weekly NPS/CSAT summaries.

---

### Phase 2 — AI Prompt-Engineering & Structured Classification
**Goal:** Convert unstructured comments into structured JSON directly inside SQLite.

- [ ] Build `src/ai_classifier.py` with a fixed category taxonomy so charts remain consistent:
  - `Water Supply`, `Roads`, `Healthcare`, `Sanitation`, `Pricing`, `Customer Service`, `Other`
- [ ] Design a structured prompt returning strict JSON:
  ```json
  {
    "category": "Water Supply",
    "sentiment": "Negative",
    "urgency": "High",
    "summary": "Low water pressure reported for 3 consecutive days."
  }
  ```
- [ ] Add **incremental processing**: query only rows in `clean_feedback` that do not yet exist in `ai_analysis`.
- [ ] Add **batching, retries, and short sleeps** to respect Gemini free-tier rate limits.
- [ ] Add a **no-key fallback classifier** (simple keyword/sentiment rules) so the pipeline still runs offline or during a demo without an API key.

**Done when:** All rows in `clean_feedback` have matching categorized entries in `ai_analysis`.

---

### Phase 3 — Trend & Anomaly Detection Engine
**Goal:** Automatically catch sudden dissatisfaction or topic volume jumps.

- [ ] Build `src/trend_detector.py` to aggregate weekly feedback volume (total & negative) by `region` + `category`.
- [ ] Compute a **4-week rolling mean** and **rolling standard deviation** (shifted so the current week doesn't skew its own baseline).
- [ ] Compute the **z-score**:
  $$z = \frac{\text{current volume} - \text{rolling mean}}{\text{rolling std}}$$
- [ ] Flag weeks where `z >= 2.0` **and** minimum volume `>= 3` (avoids false alarms from tiny counts).
- [ ] Store each alert in the `anomalies` table with a human-readable message:
  > *"Water Supply negative feedback in Ward 3 jumped 2.8σ above its 4-week average (14 vs 4.2)."*

**Done when:** Running `python src/trend_detector.py` catches and saves the injected spike(s) in `anomalies`.

---

### Phase 4 — Automated Charts & Executive Reporting
**Goal:** Produce shareable leadership summaries with minimal manual work.

- [ ] Build `src/report_generator.py` to create Matplotlib/Seaborn visuals:
  - Weekly comment volume trend by category
  - Sentiment distribution stacked bar chart by region
  - Weekly NPS & CSAT trend lines
  - Spike highlight chart (rolling baseline vs. flagged anomaly week)
- [ ] Generate **3 concise bullet-point takeaways per region** using **one Gemini call per region** (keeps API usage very low), grounded in real counts and representative negative comments.
- [ ] Export reports automatically:
  - `reports/weekly_report.html` (clean, self-contained HTML with embedded charts — opens in any browser and prints cleanly to PDF)
  - `reports/weekly_report.pdf` (optional via pure-Python `fpdf2`)

**Done when:** Opening `reports/weekly_report.html` displays crisp charts, regional metrics, anomaly alerts, and 3-bullet executive takeaways.

---

### Phase 5 — Interactive Streamlit Dashboard
**Goal:** Give stakeholders an easy, no-code UI to explore insights.

- [ ] Build `app.py` with clean sidebar filters (date range, region/ward, category, sentiment) and 5 tabs:
  1. **Overview** — KPI cards (Total Comments, Avg CSAT, NPS Score, Active Alerts) + sentiment breakdown
  2. **Trends & Alerts** — Anomaly warning cards + interactive weekly volume & spike charts
  3. **Comment Explorer** — Searchable table of raw comments with category, sentiment, urgency & summary
  4. **Executive Report** — Regional 3-bullet takeaways + download buttons for HTML, PDF, and CSV
  5. **Upload & Live Test** — Upload a new CSV to run the pipeline, or paste a single comment to test the AI classifier live

**Done when:** `streamlit run app.py` runs locally with no errors and all tabs respond smoothly to filters.

---

### Phase 6 — Easy Free Deployment & Automation
**Goal:** Host publicly for free and automate recurring updates.

- [ ] Push code to a GitHub repository (excluding `.env`).
- [ ] Deploy free on **Streamlit Community Cloud** (`share.streamlit.io`):
  - Select your GitHub repo and `app.py`
  - Add `GEMINI_API_KEY` under **Settings → Secrets**
  - Click **Deploy** (live shareable URL in ~2 minutes)
- [ ] Add optional `.github/workflows/weekly_report.yml` cron schedule (e.g., Mondays at 8:00 AM) to run ingestion → AI classification → anomaly detection → report export automatically.
- [ ] *(Optional)* Add `api.py` with **FastAPI** endpoints (`/analyze`, `/metrics`, `/anomalies`, `/health`) reusing the exact same `src/` functions.

**Done when:** The dashboard is live on a public URL and new reports can be generated automatically on schedule.

---

## 4. Recommended Build Order

1. **Phase 0 + Phase 1** — Project setup, sample data, cleaning, SQLite, NPS/CSAT
2. **Phase 2** — Gemini structured JSON classifier (+ offline fallback)
3. **Phase 3** — Rolling averages & z-score anomaly detector
4. **Phase 4** — Seaborn/Matplotlib charts & executive HTML/PDF report
5. **Phase 5** — Streamlit interactive dashboard
6. **Phase 6** — GitHub + Streamlit Community Cloud deployment (+ optional GitHub Actions / FastAPI)
