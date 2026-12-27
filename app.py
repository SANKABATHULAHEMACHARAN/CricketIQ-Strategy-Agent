"""CricketIQ — Flask Application & REST API Server.

Run locally with:
    python app.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from agent import CricketStrategyAgent
from cricket_tools import (
    CricketValidationError,
    analyze_match_situation,
    calculate_batting_strike_rate,
    calculate_bowling_economy,
    calculate_required_run_rate,
    calculate_run_rate,
    compare_players,
    compare_teams,
    simulate_match_scenarios,
)
from database import Database
from sample_data import SAMPLE_MATCH_SCENARIOS

# Load .env cleanly from project root without overriding explicit env vars
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def create_app(db_path: str | None = None) -> Flask:
    """Application factory supporting isolated test databases."""
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-cricketiq-change-in-production")
    app.config["JSON_SORT_KEYS"] = False

    resolved_db = db_path or os.environ.get("CRICKETIQ_DB_PATH") or str(BASE_DIR / "data" / "cricketiq.db")
    db = Database(resolved_db)
    agent = CricketStrategyAgent(db)

    app.config["DB"] = db
    app.config["AGENT"] = agent

    # ── Error Handlers ─────────────────────────────────────────────────────
    @app.errorhandler(CricketValidationError)
    def handle_validation_error(exc: CricketValidationError):
        return jsonify({"error": str(exc), "type": "validation_error"}), 400

    @app.errorhandler(404)
    def handle_not_found(_exc):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint not found."}), 404
        return render_template("index.html"), 404

    @app.errorhandler(500)
    def handle_server_error(_exc):
        return jsonify({"error": "An internal server error occurred. Please check server logs."}), 500

    def _json_body() -> dict[str, Any]:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise CricketValidationError("Request body must be valid JSON.")
        return data

    # ── Page Route ─────────────────────────────────────────────────────────
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/favicon.ico")
    def favicon():
        return "", 204

    # ── System & Sample Data Routes ────────────────────────────────────────
    @app.get("/api/status")
    def api_status():
        status = agent.get_status()
        status["counts"] = db.get_dashboard_counts()
        status["data_disclaimer"] = "Preloaded datasets are clearly marked SAMPLE DATA — not live match feeds."
        return jsonify(status)

    @app.get("/api/sample-scenarios")
    def api_sample_scenarios():
        return jsonify({"scenarios": SAMPLE_MATCH_SCENARIOS, "is_sample_data": True})

    # ── Match Analysis & Strategy Agent ────────────────────────────────────
    @app.post("/api/analyze-match")
    def api_analyze_match():
        body = _json_body()
        required_fields = ["match_format", "batting_team", "bowling_team", "current_score", "wickets_lost", "overs_completed"]
        missing = [f for f in required_fields if f not in body or body[f] in (None, "")]
        if missing:
            raise CricketValidationError(f"Missing required field(s): {', '.join(missing)}.")

        result = agent.run_match_strategy(body)
        saved = db.save_match_analysis(
            analysis=result["analysis"],
            ai_response=result["ai_response"],
            agent_mode=result["agent_mode"],
            tool_trace=result["tool_trace"],
        )
        return jsonify(
            {
                "id": saved["id"],
                "created_at": saved["created_at"],
                "analysis": result["analysis"],
                "simulation": result["simulation"],
                "ai_response": result["ai_response"],
                "agent_mode": result["agent_mode"],
                "model": result["model"],
                "fallback_reason": result["fallback_reason"],
                "tool_trace": result["tool_trace"],
            }
        ), 201

    @app.get("/api/history")
    def api_history():
        try:
            limit = min(100, max(1, int(request.args.get("limit", 25))))
        except ValueError:
            limit = 25
        return jsonify(
            {
                "history": db.list_match_analyses(limit=limit),
                "counts": db.get_dashboard_counts(),
            }
        )

    @app.delete("/api/history/<int:analysis_id>")
    def api_delete_history(analysis_id: int):
        if not db.delete_match_analysis(analysis_id):
            return jsonify({"error": "Analysis record not found."}), 404
        return jsonify({"deleted": True, "id": analysis_id})

    # ── Players & Teams ────────────────────────────────────────────────────
    @app.get("/api/players")
    def api_list_players():
        match_format = request.args.get("format") or None
        team = request.args.get("team") or None
        players = db.list_players(match_format=match_format, team=team)
        return jsonify({"players": players, "count": len(players)})

    @app.post("/api/players")
    def api_add_player():
        body = _json_body()
        if not str(body.get("name", "")).strip():
            raise CricketValidationError("Player name is required.")
        if not str(body.get("team", "")).strip():
            raise CricketValidationError("Team name is required.")
        player = db.add_player(body)
        return jsonify({"player": player}), 201

    @app.delete("/api/players/<int:player_id>")
    def api_delete_player(player_id: int):
        if not db.delete_player(player_id):
            return jsonify({"error": "Player not found."}), 404
        return jsonify({"deleted": True, "id": player_id})

    @app.get("/api/teams")
    def api_list_teams():
        match_format = request.args.get("format") or None
        teams = db.list_teams(match_format=match_format)
        return jsonify({"teams": teams})

    # ── Comparisons ────────────────────────────────────────────────────────
    @app.post("/api/compare-players")
    def api_compare_players():
        body = _json_body()
        focus = body.get("metric_focus", "overall")
        player_ids = body.get("player_ids") or []
        custom_players = body.get("players") or []

        selected: list[dict[str, Any]] = []
        if player_ids:
            try:
                ids = [int(i) for i in player_ids]
            except (TypeError, ValueError) as exc:
                raise CricketValidationError("player_ids must be integers.") from exc
            selected.extend(db.get_players_by_ids(ids))
        if isinstance(custom_players, list):
            selected.extend(custom_players)

        result = compare_players(selected, metric_focus=focus)
        title = " vs ".join(p["name"] for p in result["players"][:4])
        fmt = result["players"][0]["format"] if result["players"] else "T20"
        saved = None
        if body.get("save", True):
            saved = db.save_comparison(
                comparison_type="player",
                title=title,
                match_format=fmt,
                payload={"player_ids": player_ids, "metric_focus": focus},
                result=result,
            )
        return jsonify({"comparison": result, "saved": saved})

    @app.post("/api/compare-teams")
    def api_compare_teams():
        body = _json_body()
        match_format = body.get("match_format", "T20")
        team_a_name = str(body.get("team_a", "")).strip()
        team_b_name = str(body.get("team_b", "")).strip()
        if not team_a_name or not team_b_name:
            raise CricketValidationError("Both team_a and team_b names are required.")

        team_a_players = body.get("team_a_players") or db.list_players(match_format=match_format, team=team_a_name)
        team_b_players = body.get("team_b_players") or db.list_players(match_format=match_format, team=team_b_name)

        if not team_a_players:
            raise CricketValidationError(
                f"No saved {match_format} players found for '{team_a_name}'. Add players or pick another format."
            )
        if not team_b_players:
            raise CricketValidationError(
                f"No saved {match_format} players found for '{team_b_name}'. Add players or pick another format."
            )

        result = compare_teams(team_a_name, team_a_players, team_b_name, team_b_players, match_format=match_format)
        saved = None
        if body.get("save", True):
            saved = db.save_comparison(
                comparison_type="team",
                title=f"{team_a_name} vs {team_b_name} ({result['match_format']})",
                match_format=result["match_format"],
                payload={"team_a": team_a_name, "team_b": team_b_name, "match_format": result["match_format"]},
                result=result,
            )
        return jsonify({"comparison": result, "saved": saved})

    @app.get("/api/comparisons")
    def api_list_comparisons():
        return jsonify({"comparisons": db.list_comparisons(limit=25)})

    # ── Scenario Simulator ─────────────────────────────────────────────────
    @app.post("/api/simulate")
    def api_simulate():
        body = _json_body()
        res = simulate_match_scenarios(
            runs_required=body.get("runs_required"),
            balls_remaining=body.get("balls_remaining"),
            wickets_remaining=body.get("wickets_remaining"),
            projected_scoring_rate=body.get("projected_scoring_rate"),
            match_format=body.get("match_format", "T20"),
        )
        saved = None
        if body.get("save", True):
            label = str(body.get("label") or "").strip() or (
                f"{res['match_format']}: {res['inputs']['runs_required']} off {res['inputs']['balls_remaining']}b"
            )
            saved = db.save_simulation(
                label=label,
                match_format=res["match_format"],
                runs_required=res["inputs"]["runs_required"],
                balls_remaining=res["inputs"]["balls_remaining"],
                wickets_remaining=res["inputs"]["wickets_remaining"],
                projected_scoring_rate=res["inputs"]["projected_scoring_rate"],
                result=res,
            )
        return jsonify({"simulation": res, "saved": saved})

    @app.get("/api/simulations")
    def api_list_simulations():
        return jsonify({"simulations": db.list_simulations(limit=25)})

    # ── Ask CricketIQ Chat Agent ───────────────────────────────────────────
    @app.post("/api/ask")
    def api_ask():
        body = _json_body()
        question = str(body.get("question", "")).strip()
        if not question:
            raise CricketValidationError("Question cannot be empty.")
        match_context = body.get("match_context") if isinstance(body.get("match_context"), dict) else None
        session_id = str(body.get("session_id") or "default").strip() or "default"

        db.save_chat_message(role="user", content=question, session_id=session_id)
        agent_result = agent.ask_question(question, match_context=match_context)
        saved_msg = db.save_chat_message(
            role="assistant",
            content=agent_result["answer"],
            session_id=session_id,
            agent_mode=agent_result["agent_mode"],
            tool_trace=agent_result["tool_trace"],
        )

        return jsonify(
            {
                "id": saved_msg["id"],
                "answer": agent_result["answer"],
                "agent_mode": agent_result["agent_mode"],
                "model": agent_result["model"],
                "fallback_reason": agent_result["fallback_reason"],
                "tool_trace": agent_result["tool_trace"],
                "created_at": saved_msg["created_at"],
            }
        )

    @app.get("/api/chat-history")
    def api_chat_history():
        session_id = request.args.get("session_id", "default")
        return jsonify({"messages": db.list_chat_messages(session_id=session_id)})

    @app.delete("/api/chat-history")
    def api_clear_chat():
        session_id = request.args.get("session_id", "default")
        deleted = db.clear_chat_messages(session_id=session_id)
        return jsonify({"cleared": True, "deleted_count": deleted})

    # ── Direct Whitelisted Tool Runner (useful for tests & transparency) ───
    @app.post("/api/tools/<tool_name>")
    def api_direct_tool(tool_name: str):
        body = _json_body()
        direct_map = {
            "calculate_run_rate": lambda d: calculate_run_rate(
                d.get("runs"), d.get("overs_completed"), d.get("balls_completed", 0)
            ),
            "calculate_required_run_rate": lambda d: calculate_required_run_rate(
                d.get("runs_remaining"), d.get("balls_remaining")
            ),
            "calculate_batting_strike_rate": lambda d: calculate_batting_strike_rate(
                d.get("runs"), d.get("balls_faced")
            ),
            "calculate_bowling_economy": lambda d: calculate_bowling_economy(
                d.get("runs_conceded"), d.get("overs_completed"), d.get("balls_completed", 0)
            ),
            "analyze_match_situation": lambda d: analyze_match_situation(
                match_format=d.get("match_format"),
                batting_team=d.get("batting_team"),
                bowling_team=d.get("bowling_team"),
                current_score=d.get("current_score"),
                wickets_lost=d.get("wickets_lost"),
                overs_completed=d.get("overs_completed"),
                balls_completed=d.get("balls_completed", 0),
                target_score=d.get("target_score"),
                innings_number=d.get("innings_number", 1),
                overs_remaining_override=d.get("overs_remaining_override"),
            ),
            "simulate_match_scenarios": lambda d: simulate_match_scenarios(
                runs_required=d.get("runs_required"),
                balls_remaining=d.get("balls_remaining"),
                wickets_remaining=d.get("wickets_remaining"),
                projected_scoring_rate=d.get("projected_scoring_rate"),
                match_format=d.get("match_format", "T20"),
            ),
        }
        fn = direct_map.get(tool_name)
        if not fn:
            return jsonify({"error": f"Unknown tool '{tool_name}'."}), 404
        return jsonify({"tool": tool_name, "result": fn(body)})

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
