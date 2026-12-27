"""Automated test suite for CricketIQ.

Covers:
- All core cricket calculations & edge cases
- T20, ODI, and Test match situation analysis
- Invalid overs/balls/wickets/negative input handling
- SQLite persistence & Flask REST API routes
- AI Agent real tool execution (fallback + mocked Gemini multi-turn tool loop)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import CricketStrategyAgent
from app import create_app
from cricket_tools import (
    CricketValidationError,
    analyze_match_situation,
    calculate_batting_strike_rate,
    calculate_bowling_economy,
    calculate_required_run_rate,
    calculate_run_rate,
    compare_players,
    compare_teams,
    parse_overs_notation,
    simulate_match_scenarios,
)
from database import Database


# ── Cricket Calculation Unit Tests ─────────────────────────────────────────
def test_calculate_run_rate_standard_and_fractional():
    res = calculate_run_rate(runs=138, overs_completed=15, balls_completed=2)
    # 138 runs in 92 balls => (138/92)*6 = 9.0
    assert res["total_balls"] == 92
    assert res["overs_notation"] == "15.2"
    assert res["run_rate"] == 9.0


def test_calculate_run_rate_zero_balls_and_invalid():
    res0 = calculate_run_rate(0, 0, 0)
    assert res0["run_rate"] == 0.0
    with pytest.raises(CricketValidationError):
        calculate_run_rate(100, 10, 6)  # invalid ball count
    with pytest.raises(CricketValidationError):
        calculate_run_rate(-5, 2, 0)


def test_parse_overs_notation_validation():
    assert parse_overs_notation("14.3") == (14, 3)
    assert parse_overs_notation(4.0) == (4, 0)
    with pytest.raises(CricketValidationError):
        parse_overs_notation("14.6")
    with pytest.raises(CricketValidationError):
        parse_overs_notation(12.8)


def test_calculate_required_run_rate_cases():
    r1 = calculate_required_run_rate(runs_remaining=44, balls_remaining=28)
    assert r1["required_run_rate"] == round((44 / 28) * 6, 2)
    assert r1["status"] == "chase_in_progress"

    r_done = calculate_required_run_rate(runs_remaining=0, balls_remaining=12)
    assert r_done["status"] == "target_achieved"
    assert r_done["required_run_rate"] == 0.0

    r_zero = calculate_required_run_rate(runs_remaining=12, balls_remaining=0)
    assert r_zero["required_run_rate"] is None
    assert r_zero["status"] == "no_balls_remaining"

    with pytest.raises(CricketValidationError):
        calculate_required_run_rate(10, -1)


def test_batting_strike_rate_and_bowling_economy():
    sr = calculate_batting_strike_rate(78, 46)
    assert sr["strike_rate"] == round((78 / 46) * 100, 2)
    assert calculate_batting_strike_rate(0, 0)["strike_rate"] == 0.0

    econ = calculate_bowling_economy(31, 3, 4)  # 22 balls
    assert econ["total_balls"] == 22
    assert econ["economy_rate"] == round((31 / 22) * 6, 2)

    with pytest.raises(CricketValidationError):
        calculate_bowling_economy(20, 3, 7)


# ── Multi-Format Match Analysis Tests ──────────────────────────────────────
def test_analyze_t20_chase():
    res = analyze_match_situation(
        match_format="T20",
        batting_team="India",
        bowling_team="South Africa",
        current_score=138,
        wickets_lost=4,
        overs_completed=15,
        balls_completed=2,
        target_score=182,
        innings_number=2,
    )
    assert res["match_format"] == "T20"
    assert res["runs_remaining"] == 44
    assert res["balls_remaining"] == 28
    assert res["wickets_remaining"] == 6
    assert res["current_run_rate"] == 9.0
    assert res["required_run_rate"] == round((44 / 28) * 6, 2)
    assert "Middle" in res["match_phase"] or "Death" in res["match_phase"]


def test_analyze_odi_and_over_limits():
    odi = analyze_match_situation(
        match_format="ODI",
        batting_team="Australia",
        bowling_team="England",
        current_score=194,
        wickets_lost=3,
        overs_completed=34,
        balls_completed=4,
        target_score=308,
        innings_number=2,
    )
    assert odi["balls_bowled"] == 208
    assert odi["balls_remaining"] == 92
    assert odi["runs_remaining"] == 114

    with pytest.raises(CricketValidationError):
        analyze_match_situation("T20", "A", "B", 180, 3, 21, 0)
    with pytest.raises(CricketValidationError):
        analyze_match_situation("ODI", "A", "B", 310, 11, 45, 0)


def test_analyze_test_fourth_innings_and_first_innings():
    t4 = analyze_match_situation(
        match_format="Test",
        batting_team="England",
        bowling_team="India",
        current_score=212,
        wickets_lost=5,
        overs_completed=56,
        balls_completed=0,
        target_score=345,
        innings_number=4,
        overs_remaining_override=34.0,
    )
    assert t4["match_format"] == "Test"
    assert t4["runs_remaining"] == 133
    assert t4["balls_remaining"] == 204
    assert t4["required_run_rate"] == round((133 / 204) * 6, 2)

    t1 = analyze_match_situation(
        match_format="Test",
        batting_team="India",
        bowling_team="England",
        current_score=240,
        wickets_lost=3,
        overs_completed=72,
        balls_completed=0,
        innings_number=1,
    )
    assert t1["required_run_rate"] is None
    assert t1["balls_remaining"] is None


def test_compare_players_and_teams():
    p1 = {
        "name": "Player A",
        "team": "India",
        "role": "Batter",
        "format": "T20",
        "runs": 300,
        "balls_faced": 200,
        "dismissals": 6,
        "fours": 25,
        "sixes": 10,
        "bowling_overs": 0,
        "runs_conceded": 0,
        "wickets": 0,
    }
    p2 = {
        "name": "Player B",
        "team": "Australia",
        "role": "All-rounder",
        "format": "T20",
        "runs": 220,
        "balls_faced": 140,
        "dismissals": 5,
        "fours": 18,
        "sixes": 12,
        "bowling_overs": 20,
        "runs_conceded": 150,
        "wickets": 10,
    }
    comp = compare_players([p1, p2], metric_focus="overall")
    assert comp["leaders"]["runs_leader"] == "Player A"
    assert comp["leaders"]["wicket_leader"] == "Player B"

    t_comp = compare_teams("India", [p1], "Australia", [p2], match_format="T20")
    assert t_comp["team_a"]["total_runs"] == 300
    assert t_comp["team_b"]["total_wickets"] == 10


def test_team_comparison_keeps_missing_bowling_stats_as_na():
    batter_a = {"name": "A Batter", "team": "A", "format": "ODI", "runs": 100, "balls_faced": 90, "dismissals": 2, "fours": 10, "sixes": 2}
    batter_b = {"name": "B Batter", "team": "B", "format": "ODI", "runs": 80, "balls_faced": 75, "dismissals": 2, "fours": 8, "sixes": 1}
    result = compare_teams("India", [batter_a], "England", [batter_b], match_format="ODI")
    assert result["team_a"]["team_economy"] is None
    assert result["team_a"]["top_bowler"] is None
    economy_row = next(row for row in result["category_breakdown"] if row["metric"].startswith("Bowling Economy"))
    assert economy_row["team_a"] is None
    assert economy_row["team_b"] is None
    assert economy_row["edge"] == "N/A"


def test_boundary_validation_and_scenario_simulator():
    with pytest.raises(CricketValidationError):
        compare_players(
            [
                {"name": "Bad", "runs": 10, "balls_faced": 5, "fours": 5, "sixes": 0},
                {"name": "Ok", "runs": 50, "balls_faced": 30, "fours": 4, "sixes": 1},
            ]
        )

    sim = simulate_match_scenarios(
        runs_required=44,
        balls_remaining=28,
        wickets_remaining=6,
        projected_scoring_rate=9.0,
        match_format="T20",
    )
    assert "ESTIMATE" in sim["disclaimer"].upper()
    assert len(sim["scenarios"]) >= 4
    assert all(len(s["progression"]) >= 3 for s in sim["scenarios"])

    with pytest.raises(CricketValidationError):
        simulate_match_scenarios(0, 20, 5, 8.0)
    with pytest.raises(CricketValidationError):
        simulate_match_scenarios(50, 121, 5, 9.0, "T20")
    with pytest.raises(CricketValidationError):
        simulate_match_scenarios(50, 301, 5, 6.0, "ODI")
    assert simulate_match_scenarios(50, 2700, 5, 3.5, "Test")["match_format"] == "Test"


# ── Flask API & Database Integration Tests ─────────────────────────────────
@pytest.fixture
def client(tmp_path):
    db_file = tmp_path / "test_cricketiq.db"
    os.environ["GEMINI_API_KEY"] = ""  # force clean deterministic mode in tests
    app = create_app(db_path=str(db_file))
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_api_status_and_sample_scenarios(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    data = r.get_json()
    assert data["gemini_configured"] is False
    assert "GEMINI_API_KEY" not in str(data)
    assert data["counts"]["players_count"] >= 10

    s = client.get("/api/sample-scenarios")
    assert s.status_code == 200
    assert s.get_json()["is_sample_data"] is True


def test_api_match_analysis_and_history_lifecycle(client):
    payload = {
        "match_format": "T20",
        "batting_team": "India",
        "bowling_team": "South Africa",
        "current_score": 138,
        "wickets_lost": 4,
        "overs_completed": 15,
        "balls_completed": 2,
        "target_score": 182,
        "innings_number": 2,
    }
    res = client.post("/api/analyze-match", json=payload)
    assert res.status_code == 201
    body = res.get_json()
    assert body["analysis"]["current_run_rate"] == 9.0
    assert body["agent_mode"] == "deterministic_fallback"
    assert len(body["tool_trace"]) == 2
    assert body["tool_trace"][0]["tool"] == "analyze_match_situation"
    assert body["tool_trace"][1]["tool"] == "simulate_match_scenarios"

    # History retrieved
    hist = client.get("/api/history").get_json()["history"]
    assert len(hist) == 1
    assert hist[0]["id"] == body["id"]

    # Delete history record
    del_r = client.delete(f"/api/history/{body['id']}")
    assert del_r.status_code == 200
    assert len(client.get("/api/history").get_json()["history"]) == 0


def test_api_invalid_inputs_return_400(client):
    bad = client.post(
        "/api/analyze-match",
        json={
            "match_format": "T20",
            "batting_team": "India",
            "bowling_team": "England",
            "current_score": 120,
            "wickets_lost": 4,
            "overs_completed": 12,
            "balls_completed": 7,  # invalid ball count
        },
    )
    assert bad.status_code == 400
    assert "error" in bad.get_json()


def test_api_players_compare_teams_simulate_ask(client):
    # Create custom player
    add = client.post(
        "/api/players",
        json={
            "name": "Test Custom Batter",
            "team": "India",
            "role": "Batter",
            "format": "T20",
            "runs": 180,
            "balls_faced": 120,
            "dismissals": 3,
            "fours": 16,
            "sixes": 8,
            "bowling_overs": "0",
            "runs_conceded": 0,
            "wickets": 0,
        },
    )
    assert add.status_code == 201
    custom_id = add.get_json()["player"]["id"]

    # Compare two players
    players = client.get("/api/players?format=T20").get_json()["players"]
    other_id = next(p["id"] for p in players if p["id"] != custom_id)
    comp = client.post(
        "/api/compare-players",
        json={"player_ids": [custom_id, other_id], "metric_focus": "batting"},
    )
    assert comp.status_code == 200
    assert "comparison" in comp.get_json()

    # Team comparison
    tcomp = client.post(
        "/api/compare-teams",
        json={"match_format": "T20", "team_a": "India", "team_b": "Australia"},
    )
    assert tcomp.status_code == 200
    assert "overall_edge" in tcomp.get_json()["comparison"]

    # Simulate
    sim = client.post(
        "/api/simulate",
        json={
            "match_format": "ODI",
            "runs_required": 90,
            "balls_remaining": 72,
            "wickets_remaining": 6,
            "projected_scoring_rate": 6.8,
        },
    )
    assert sim.status_code == 200
    assert len(sim.get_json()["simulation"]["scenarios"]) >= 4

    # Ask CricketIQ fallback tool dispatch
    ask = client.post("/api/ask", json={"question": "We need 54 runs off 30 balls, what is the RRR?"})
    assert ask.status_code == 200
    ask_body = ask.get_json()
    assert any(t["tool"] == "calculate_required_run_rate" for t in ask_body["tool_trace"])
    assert "10.8" in ask_body["answer"]

    # Direct tool runner
    dt = client.post("/api/tools/calculate_batting_strike_rate", json={"runs": 50, "balls_faced": 25})
    assert dt.status_code == 200
    assert dt.get_json()["result"]["strike_rate"] == 200.0


def test_agent_mocked_gemini_tool_calling_loop(tmp_path):
    """Verify the Gemini orchestration loop genuinely executes tool calls and loops back."""
    db = Database(str(tmp_path / "gemini_loop.db"))
    agent = CricketStrategyAgent(db)

    first_resp = SimpleNamespace(
        function_calls=[SimpleNamespace(name="calculate_batting_strike_rate", args={"runs": 72, "balls_faced": 45})],
        candidates=[SimpleNamespace(content={"role": "model", "parts": []})],
        text="",
    )
    second_resp = SimpleNamespace(
        function_calls=[],
        candidates=[SimpleNamespace(content={"role": "model", "parts": []})],
        text="### Situation Verdict\nVerified strike rate is **160.00** (72 off 45 balls).",
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [first_resp, second_resp]

    with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-test-key-for-unit-mock"}):
        with patch("google.genai.Client", return_value=mock_client):
            result = agent.ask_question("What is the strike rate for 72 off 45 balls?")

    assert result["agent_mode"] == "gemini_live"
    assert len(result["tool_trace"]) == 1
    assert result["tool_trace"][0]["tool"] == "calculate_batting_strike_rate"
    assert result["tool_trace"][0]["result"]["strike_rate"] == 160.0
    assert "160.00" in result["answer"]
    assert mock_client.models.generate_content.call_count == 2
