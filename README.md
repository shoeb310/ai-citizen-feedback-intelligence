# AI-Assisted Citizen Feedback & Consumer Trend Intelligence Pipeline

A simple, **100% free-tier** pipeline that turns messy open-ended survey comments and numerical ratings into categorized themes, sentiment scores, anomaly alerts, and shareable executive reports.

## Quick Setup

1. **Create & activate a virtual environment** (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Add your free Gemini API key** (optional — offline fallback works out of the box):
   - Copy `.env.example` to `.env`
   - Paste your free Google AI Studio key into `GEMINI_API_KEY`
   - Default model: `gemini-3.5-flash-lite` (override via `GEMINI_MODEL` in `.env` anytime)

## Run the Full Pipeline

```powershell
python src/generate_sample_data.py   # Phase 1a: Create messy 2025 starter CSV
python src/ingest_clean.py           # Phase 1b: Clean, compute NPS/CSAT, save to SQLite
python src/ai_classifier.py          # Phase 2:  Classify comments -> JSON in SQLite
python src/trend_detector.py         # Phase 3:  Rolling avg + z-score spike detection
python src/report_generator.py       # Phase 4:  Charts + 3-bullet summaries -> HTML/PDF
streamlit run app.py                 # Phase 5:  Launch interactive dashboard
```

## Free Deployment (Streamlit Community Cloud)

1. Push this folder to a GitHub repository (`.env` is already ignored by `.gitignore`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, choose your repo, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_free_gemini_api_key_here"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
5. Click **Deploy** — you get a live public link in ~2 minutes. On first boot, the app automatically seeds itself with the 2025 starter dataset.

## Automated Weekly Reports (GitHub Actions)

- `.github/workflows/weekly_report.yml` runs every Monday at **08:00 UTC** (or manually from the **Actions** tab).
- Add `GEMINI_API_KEY` under **GitHub Repo → Settings → Secrets and variables → Actions** to use live Gemini classification.
- Each run uploads `reports/weekly_report.html` (and PDF if `fpdf2` is installed) as a downloadable artifact.

## Optional REST API (FastAPI)

```powershell
pip install fastapi uvicorn
uvicorn api:app --reload
```
Endpoints: `/health`, `POST /analyze`, `GET /metrics`, `GET /anomalies`, and interactive docs at `/docs`.

## Project Layout

```text
├── app.py                              # Interactive Streamlit dashboard
├── api.py                              # Optional FastAPI wrapper
├── .github/workflows/weekly_report.yml # Free weekly GitHub Actions job
├── src/
│   ├── generate_sample_data.py         # 2025 messy sample survey CSV generator
│   ├── db.py                           # SQLite schema & helpers
│   ├── ingest_clean.py                 # Cleaning + NPS/CSAT calculation
│   ├── ai_classifier.py                # Gemini 3.5 Flash-Lite JSON classifier + fallback
│   ├── trend_detector.py               # 4-week rolling average + z-score alerts
│   └── report_generator.py             # Matplotlib/Seaborn charts + HTML/PDF report
├── data/
│   ├── sample_feedback.csv             # Generated 2025 raw survey data
│   └── feedback.db                     # SQLite database
└── reports/
    └── weekly_report.html              # Self-contained shareable executive report
```
