# CricketIQ — AI Cricket Strategy & Match Analyst Agent

CricketIQ is an AI-powered cricket strategy and match analytics web platform built for **T20, ODI, and Test cricket**. Instead of acting as a generic chatbot or static dashboard, CricketIQ pairs the **official Google Gemini SDK (`google-genai`)** with a **real function-calling tool loop**, deterministic cricket calculation modules, SQLite persistence, and an interactive Chart.js analytics dashboard.

> **Sample Data Notice:** Preloaded match scenarios and player statistics are realistic **SAMPLE DATA** provided strictly for hackathon demonstration and testing. They are **not** live match scores or real-time feeds. Manual match and player entry works at all times.

---

## Key Features

- **Match Situation Analyzer (T20, ODI, Test)** — Computes current run rate (CRR), required run rate (RRR), runs remaining, balls remaining, wickets remaining, match phase, linear projections, and advantage estimates with strict overs/balls/wickets validation.
- **Genuine AI Cricket Strategy Agent (`agent.py`)** — Uses `google-genai` multi-turn function calling to select and execute real Python tools, inspects JSON outputs, logs an expandable **Agent Tool Execution Trace** (arguments, output, duration in ms), and synthesizes grounded tactical advice.
- **Safe Fallback Orchestration** — When `GEMINI_API_KEY` is missing or the API is unavailable, CricketIQ transparently switches to local deterministic tool-agent fallback mode so every core calculation and tool trace still works without crashing.
- **Player Performance Analyzer** — Full batting & bowling stats in SQLite (`runs`, `balls`, `average`, `strike rate`, `4s/6s`, `overs`, `wickets`, `economy`, `bowling average`) with custom player entry and multi-player comparison charts.
- **Match Scenario Simulator** — Compares Conservative, Baseline, Accelerated, All-Out Attack, and Required-Rate Parity scoring paths with Chart.js trajectories. Format-specific legal-ball limits are validated (T20: 120, ODI: 300, Test: 2,700 reference balls). Wicket-loss figures are explicitly heuristic; the app does not claim unsupported win probabilities.
- **Team Comparison** — Head-to-head team aggregation across supplied player records for T20, ODI, or Test cricket.
- **Ask CricketIQ Chat** — Conversational AI agent with optional active-match context attachment, persistent SQLite chat history, and inspectable tool-execution traces.
- **Analysis History** — SQLite storage for match analyses, player/team comparisons, and scenario simulations.

---

## Architecture

```text
CricketIQ/
├── app.py                  # Flask app factory & REST API routes
├── agent.py                # Google Gemini (google-genai) tool-calling agent + fallback
├── cricket_tools.py        # Pure, validated cricket analysis & calculation tools
├── database.py             # SQLite persistence layer
├── sample_data.py          # Clearly labeled sample T20/ODI/Test dataset
├── templates/
│   └── index.html          # Dark-navy sports analytics dashboard UI
├── static/
│   ├── css/styles.css      # Responsive dark navy + emerald design system
│   └── js/app.js           # Chart.js visualizations, forms & agent trace UI
├── tests/
│   └── test_cricketiq.py   # Pytest suite (tools, formats, API, mocked Gemini loop)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### Callable Agent Tools (`cricket_tools.py` & `agent.py`)

1. `calculate_run_rate()`
2. `calculate_required_run_rate()`
3. `calculate_batting_strike_rate()`
4. `calculate_bowling_economy()`
5. `analyze_match_situation()`
6. `compare_players()`
7. `simulate_match_scenarios()`
8. `list_saved_players()` (database lookup helper for Ask CricketIQ)

---

## Setup Instructions

### 1. Create a virtual environment & install dependencies

```bash
cd CricketIQ
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and add your Gemini API key (optional for local calculation fallback, required for live Gemini narrative reasoning):

```bash
cp .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
PORT=5000
```

> **Security:** Never commit `.env` or place API keys in frontend JavaScript. `.gitignore` already excludes `.env` and local SQLite `.db` files.

### 3. Run the application

```bash
python app.py
```

Open `http://localhost:5000` in your browser.

---

## Running Tests

Run the full automated test suite with pytest:

```bash
pytest -v
```

Tests verify:
- All cricket formulas and decimal overs validation (`.0`–`.5` only)
- T20 (20 ov), ODI (50 ov), and Test (4 innings / custom remaining overs) logic
- Boundary, wicket, over-limit, and negative input validation
- Flask REST API routes & SQLite persistence lifecycle
- Fallback tool execution and mocked `google-genai` multi-turn function-calling loop

---

## Deployment Instructions

### Production WSGI (Gunicorn)

```bash
gunicorn -w 2 -b 0.0.0.0:8000 "app:create_app()"
```

Set these environment variables in your host (Render, Railway, Cloud Run, Fly.io, etc.):
- `GEMINI_API_KEY` — Your Gemini API key stored in host secrets
- `GEMINI_MODEL` — e.g. `gemini-2.5-flash`
- `SECRET_KEY` — Strong random string
- `CRICKETIQ_DB_PATH` — Path to a persistent volume for SQLite (e.g. `/data/cricketiq.db`)
- `FLASK_DEBUG=0`

### Google Cloud Run (Optional)

```bash
gcloud run deploy cricketiq \
  --source . \
  --region asia-south1 \
  --set-env-vars "GEMINI_MODEL=gemini-2.5-flash,FLASK_DEBUG=0" \
  --set-secrets "GEMINI_API_KEY=GEMINI_API_KEY:latest" \
  --allow-unauthenticated
```

---

## Disclaimer

- Sample match scenarios and preloaded player statistics are **demonstration data only** and do not represent live match scores.
- Scenario run totals are mathematical projections. Wicket-loss figures are **heuristic risk estimates**, not measured outcomes. CricketIQ does not calculate or claim a win probability from this simulator.
