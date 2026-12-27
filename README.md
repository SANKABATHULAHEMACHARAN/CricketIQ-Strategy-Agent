# CricketIQ — AI Cricket Strategy Agent

CricketIQ is a cricket analytics and strategy web application for **T20, ODI, and Test cricket**. It combines validated cricket calculations, player and team statistics, scenario simulation, match analysis, and an AI-assisted chat interface in one dashboard.

> **Demo-data notice:** The bundled player records and preloaded match scenarios are sample data for demonstration. They are not live scores or a real-time cricket feed. Do not present them as live match information.

## Dashboard

![CricketIQ dashboard](docs/screenshots/dashboard.png)

## What CricketIQ can do

- **Match Analyzer:** Review a match situation using score, wickets, overs, target, current run rate (CRR), and required run rate (RRR).
- **Player Analyzer:** Inspect and compare batting and bowling statistics stored in the local database.
- **Scenario Simulator:** Compare conservative, baseline, accelerated, and attacking scoring-rate projections. These are mathematical projections, not guaranteed outcomes.
- **Team Comparison:** Aggregate the supplied player records for two teams and compare batting and bowling categories.
- **Ask CricketIQ:** Ask cricket questions through the agent interface. When configured, Gemini can select available cricket tools; otherwise, the local deterministic fallback handles supported requests.
- **Analysis History:** Review analyses saved in the SQLite database.

## Technology stack

- Python and Flask
- Google Gemini SDK (`google-genai`) for optional AI reasoning and tool calling
- SQLite for local persistence
- HTML, CSS, and JavaScript
- Chart.js for data visualizations
- Pytest for automated tests

## How the system works

```text
User
 |
 v
Flask web application
 |
 +--------------------+----------------------+
 |                    |                      |
 v                    v                      v
Dashboard/API     Ask CricketIQ         SQLite database
 |                    |
 v                    v
Cricket tools      Agent orchestration
 |                    |
 v                    +------ Gemini API (optional)
Validated results          |
 |                         v
 +--------------------> Tool execution
                           |
                           v
                    Grounded response
```

The cricket calculation functions are deterministic: the same valid inputs produce the same calculated result. Gemini is an optional reasoning layer; it should not be treated as the source of truth for arithmetic. When Gemini is not configured or unavailable, supported requests can use the local fallback.

## Run locally

### 1. Get the code

```bash
git clone https://github.com/SANKABATHULAHEMACHARAN/CricketIQ-Strategy-Agent.git
cd CricketIQ-Strategy-Agent
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
py -m pip install -r requirements.txt
```

On macOS or Linux, use `python -m pip` if `py` is unavailable.

### 4. Configure environment variables

Copy `.env.example` to `.env` and add your own Gemini API key if you want Gemini-powered reasoning.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

Edit `.env` locally:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.5-flash
FLASK_ENV=development
FLASK_DEBUG=0
PORT=5000
CRICKETIQ_DB_PATH=data/cricketiq.db
SECRET_KEY=replace_with_a_long_random_secret
```

The Gemini key is optional for the local deterministic fallback, but required for Gemini API calls. Never commit `.env`, paste API keys into source code, or expose them in screenshots.

### 5. Start the application

```bash
py app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Run tests

```bash
py -m pytest -v
```

Run tests before a hackathon demo and fix failures rather than relying only on a successful server startup.

## Example questions for the demo

1. `A bowler gives 31 runs in 3.4 overs. Calculate economy.`
2. `We need 54 runs from 30 balls. Calculate the required run rate.`
3. `Compare Virat Kohli and Suryakumar Yadav.`
4. `Analyze this match situation and explain the pressure factors.`

For cricket overs notation, `3.4 overs` means 3 overs and 4 balls, not 3.4 decimal overs.

## Current limitations

- Preloaded match and player records are sample/demo data, not live cricket data.
- Team and player comparisons are only as reliable as the records stored in the database.
- Scenario projections are simplified run-rate models. They are not match-result guarantees.
- AI responses depend on API availability and configuration. The local fallback supports a defined set of deterministic tools, not unrestricted conversational reasoning.

## Security

- Keep `.env` out of Git.
- Store API keys as environment variables or deployment secrets.
- Do not commit personal credentials, local secrets, or private datasets.

## Hackathon demo checklist

- [ ] Install dependencies in a clean environment.
- [ ] Run the automated test suite.
- [ ] Verify each dashboard module with valid and invalid inputs.
- [ ] Confirm the app clearly labels sample data.
- [ ] Test Gemini mode and local fallback mode separately.
- [ ] Confirm no API key appears in the repository or screenshots.

## License

See [LICENSE](LICENSE).
