"""CricketIQ AI Strategy Agent — Gemini Function-Calling Orchestrator.

Implements a genuine multi-step agent loop using the official `google-genai` SDK:
1. Understands the user's cricket question or match situation.
2. Selects and invokes real callable tools in `cricket_tools.py` / `database.py`.
3. Records an inspectable tool-execution trace (inputs, outputs, latency, errors).
4. Feeds real tool results back into Gemini for evaluation and strategic reasoning.
5. Falls back safely to deterministic tool execution when GEMINI_API_KEY is missing
   or the Gemini API is unreachable — never crashing or faking tool outputs.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable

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

SYSTEM_INSTRUCTION = """You are CricketIQ, an elite AI Cricket Strategy & Match Analyst Agent supporting T20, ODI, and Test cricket.

STRICT GROUNDING RULES:
1. ALWAYS call the provided cricket analysis tools to compute run rates, required rates, strike rates, bowling economy, match analysis, player comparisons, team comparisons, or scenario simulations. Never do mental arithmetic when a tool exists.
2. NEVER invent live scores, historical stats, player figures, or match results that were not supplied by the user or returned by a tool.
3. Clearly note when scenario simulations are mathematical ESTIMATES rather than guaranteed predictions.
4. Distinguish clearly between sample demonstration data and user-supplied data when relevant.
5. After reviewing tool results, deliver crisp, hackathon-ready tactical insights structured with:
   - **Situation Verdict** (grounded directly in tool numbers)
   - **Recommended Strategy** (actionable batting/bowling plans, matchup cues, phase tactics)
   - **Why This Works** (explain the cricket logic linked directly to the calculated metrics)
   - **Key Risks & Watchouts**
6. Keep responses clear, analytical, concise, and free of hype or fluff.
"""


def _build_gemini_tool_declarations() -> list[dict[str, Any]]:
    """Explicit JSON schemas for all callable CricketIQ tools."""
    return [
        {
            "name": "calculate_run_rate",
            "description": "Calculate current run rate (runs per over) given total runs, complete overs, and extra balls (0-5).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs": {"type": "INTEGER", "description": "Total runs scored so far."},
                    "overs_completed": {"type": "INTEGER", "description": "Complete 6-ball overs bowled."},
                    "balls_completed": {"type": "INTEGER", "description": "Extra balls in current over (0 to 5)."},
                },
                "required": ["runs", "overs_completed"],
            },
        },
        {
            "name": "calculate_required_run_rate",
            "description": "Calculate required run rate (runs per over) given runs remaining and legal balls remaining.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs_remaining": {"type": "INTEGER", "description": "Runs still required to reach the target."},
                    "balls_remaining": {"type": "INTEGER", "description": "Legal deliveries remaining."},
                },
                "required": ["runs_remaining", "balls_remaining"],
            },
        },
        {
            "name": "calculate_batting_strike_rate",
            "description": "Calculate batting strike rate = (runs / balls_faced) * 100.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs": {"type": "INTEGER", "description": "Runs scored by batter."},
                    "balls_faced": {"type": "INTEGER", "description": "Legal balls faced by batter."},
                },
                "required": ["runs", "balls_faced"],
            },
        },
        {
            "name": "calculate_bowling_economy",
            "description": "Calculate bowling economy rate = runs_conceded / decimal_overs.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs_conceded": {"type": "INTEGER", "description": "Runs conceded by bowler."},
                    "overs_completed": {"type": "INTEGER", "description": "Complete overs bowled."},
                    "balls_completed": {"type": "INTEGER", "description": "Extra legal balls in current over (0 to 5)."},
                },
                "required": ["runs_conceded", "overs_completed"],
            },
        },
        {
            "name": "analyze_match_situation",
            "description": "Perform full format-aware match situation analysis for T20, ODI, or Test cricket.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "match_format": {"type": "STRING", "description": "T20, ODI, or Test."},
                    "batting_team": {"type": "STRING", "description": "Name of batting team."},
                    "bowling_team": {"type": "STRING", "description": "Name of bowling team."},
                    "current_score": {"type": "INTEGER", "description": "Current runs scored."},
                    "wickets_lost": {"type": "INTEGER", "description": "Wickets lost (0 to 10)."},
                    "overs_completed": {"type": "INTEGER", "description": "Complete overs bowled."},
                    "balls_completed": {"type": "INTEGER", "description": "Extra balls in current over (0 to 5)."},
                    "target_score": {"type": "INTEGER", "description": "Target score for a chase (optional)."},
                    "innings_number": {"type": "INTEGER", "description": "1-2 for T20/ODI, 1-4 for Test."},
                    "overs_remaining_override": {"type": "NUMBER", "description": "Optional explicit overs remaining in Test match."},
                },
                "required": [
                    "match_format",
                    "batting_team",
                    "bowling_team",
                    "current_score",
                    "wickets_lost",
                    "overs_completed",
                ],
            },
        },
        {
            "name": "compare_players",
            "description": "Compare two or more saved database players by their names or IDs using real stored stats.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "player_names": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                        "description": "Names of players from the CricketIQ database to compare.",
                    },
                    "metric_focus": {
                        "type": "STRING",
                        "description": "One of 'overall', 'batting', or 'bowling'.",
                    },
                },
                "required": ["player_names"],
            },
        },
        {
            "name": "simulate_match_scenarios",
            "description": "Simulate multiple scoring-rate scenarios for a chase. All results are estimates, not guarantees.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs_required": {"type": "INTEGER", "description": "Runs still required."},
                    "balls_remaining": {"type": "INTEGER", "description": "Legal deliveries remaining."},
                    "wickets_remaining": {"type": "INTEGER", "description": "Wickets remaining (1 to 10)."},
                    "projected_scoring_rate": {"type": "NUMBER", "description": "Projected baseline run rate (RPO)."},
                    "match_format": {"type": "STRING", "description": "T20, ODI, or Test."},
                },
                "required": [
                    "runs_required",
                    "balls_remaining",
                    "wickets_remaining",
                    "projected_scoring_rate",
                ],
            },
        },
        {
            "name": "list_saved_players",
            "description": "Retrieve players stored in the CricketIQ SQLite database (clearly tagged sample or custom).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "match_format": {"type": "STRING", "description": "Optional format filter: T20, ODI, or Test."},
                    "team": {"type": "STRING", "description": "Optional team name filter."},
                },
            },
        },
    ]


class CricketStrategyAgent:
    """Orchestrates Gemini tool calling with a transparent trace and safe fallback."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self.tool_registry: dict[str, Callable[..., dict[str, Any]]] = {
            "calculate_run_rate": self._tool_calculate_run_rate,
            "calculate_required_run_rate": self._tool_calculate_required_run_rate,
            "calculate_batting_strike_rate": self._tool_calculate_batting_strike_rate,
            "calculate_bowling_economy": self._tool_calculate_bowling_economy,
            "analyze_match_situation": self._tool_analyze_match_situation,
            "compare_players": self._tool_compare_players_by_name,
            "simulate_match_scenarios": self._tool_simulate_match_scenarios,
            "list_saved_players": self._tool_list_saved_players,
        }

    # ── Status & Configuration ─────────────────────────────────────────────
    def get_api_key(self) -> str | None:
        raw = os.environ.get("GEMINI_API_KEY", "").strip()
        if not raw or raw.lower().startswith("your_gemini") or raw == "replace_me":
            return None
        return raw

    def get_model_name(self) -> str:
        return os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"

    def get_status(self) -> dict[str, Any]:
        has_key = self.get_api_key() is not None
        return {
            "gemini_configured": has_key,
            "model": self.get_model_name(),
            "mode": "gemini_live" if has_key else "deterministic_fallback",
            "available_tools": list(self.tool_registry.keys()),
        }

    # ── Tool Wrappers (always real execution) ──────────────────────────────
    def _tool_calculate_run_rate(self, **kwargs: Any) -> dict[str, Any]:
        return calculate_run_rate(
            runs=kwargs.get("runs", 0),
            overs_completed=kwargs.get("overs_completed", 0),
            balls_completed=kwargs.get("balls_completed", 0),
        )

    def _tool_calculate_required_run_rate(self, **kwargs: Any) -> dict[str, Any]:
        return calculate_required_run_rate(
            runs_remaining=kwargs.get("runs_remaining", 0),
            balls_remaining=kwargs.get("balls_remaining", 0),
        )

    def _tool_calculate_batting_strike_rate(self, **kwargs: Any) -> dict[str, Any]:
        return calculate_batting_strike_rate(
            runs=kwargs.get("runs", 0),
            balls_faced=kwargs.get("balls_faced", 0),
        )

    def _tool_calculate_bowling_economy(self, **kwargs: Any) -> dict[str, Any]:
        return calculate_bowling_economy(
            runs_conceded=kwargs.get("runs_conceded", 0),
            overs_completed=kwargs.get("overs_completed", 0),
            balls_completed=kwargs.get("balls_completed", 0),
        )

    def _tool_analyze_match_situation(self, **kwargs: Any) -> dict[str, Any]:
        return analyze_match_situation(
            match_format=kwargs.get("match_format", "T20"),
            batting_team=kwargs.get("batting_team", "Batting Team"),
            bowling_team=kwargs.get("bowling_team", "Bowling Team"),
            current_score=kwargs.get("current_score", 0),
            wickets_lost=kwargs.get("wickets_lost", 0),
            overs_completed=kwargs.get("overs_completed", 0),
            balls_completed=kwargs.get("balls_completed", 0),
            target_score=kwargs.get("target_score"),
            innings_number=kwargs.get("innings_number", 1),
            overs_remaining_override=kwargs.get("overs_remaining_override"),
        )

    def _tool_compare_players_by_name(self, **kwargs: Any) -> dict[str, Any]:
        names = kwargs.get("player_names") or []
        focus = kwargs.get("metric_focus", "overall")
        if not isinstance(names, list) or len(names) < 2:
            raise CricketValidationError("Provide at least 2 player names to compare.")
        all_players = self.db.list_players()
        matched: list[dict[str, Any]] = []
        missing: list[str] = []
        for raw_name in names:
            needle = str(raw_name).strip().lower()
            found = next(
                (p for p in all_players if needle in p["name"].lower()),
                None,
            )
            if found:
                matched.append(found)
            else:
                missing.append(str(raw_name))
        if len(matched) < 2:
            return {
                "tool": "compare_players",
                "error": f"Could not find at least 2 matching saved players. Missing: {missing}. Available players include: {[p['name'] for p in all_players[:10]]}",
            }
        return compare_players(matched, metric_focus=focus)

    def _tool_simulate_match_scenarios(self, **kwargs: Any) -> dict[str, Any]:
        return simulate_match_scenarios(
            runs_required=kwargs.get("runs_required", 0),
            balls_remaining=kwargs.get("balls_remaining", 0),
            wickets_remaining=kwargs.get("wickets_remaining", 1),
            projected_scoring_rate=kwargs.get("projected_scoring_rate", 6.0),
            match_format=kwargs.get("match_format", "T20"),
        )

    def _tool_list_saved_players(self, **kwargs: Any) -> dict[str, Any]:
        players = self.db.list_players(
            match_format=kwargs.get("match_format"),
            team=kwargs.get("team"),
        )
        return {
            "tool": "list_saved_players",
            "count": len(players),
            "note": "Players flagged is_sample=True are demonstration sample data, not live stats.",
            "players": [
                {
                    "id": p["id"],
                    "name": p["name"],
                    "team": p["team"],
                    "role": p["role"],
                    "format": p["format"],
                    "runs": p["runs"],
                    "strike_rate": p["strike_rate"],
                    "batting_average": p["batting_average"],
                    "wickets": p["wickets"],
                    "economy_rate": p["economy_rate"],
                    "is_sample": p["is_sample"],
                }
                for p in players[:20]
            ],
        }

    def execute_tool(
        self, tool_name: str, arguments: dict[str, Any], step: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute a registered tool safely and return (result_dict, trace_entry)."""
        t0 = time.perf_counter()
        fn = self.tool_registry.get(tool_name)
        if not fn:
            err = {"error": f"Unknown tool '{tool_name}'."}
            return err, {
                "step": step,
                "tool": tool_name,
                "arguments": arguments,
                "result": err,
                "status": "error",
                "duration_ms": 0.0,
            }
        try:
            res = fn(**(arguments or {}))
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            status = "error" if "error" in res else "success"
            trace = {
                "step": step,
                "tool": tool_name,
                "arguments": arguments,
                "result": res,
                "status": status,
                "duration_ms": elapsed,
            }
            return res, trace
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            err = {"error": str(exc)}
            return err, {
                "step": step,
                "tool": tool_name,
                "arguments": arguments,
                "result": err,
                "status": "error",
                "duration_ms": elapsed,
            }

    # ── Gemini Multi-Turn Tool-Calling Loop ────────────────────────────────
    def _run_gemini_loop(
        self, prompt: str, context_note: str | None = None, max_turns: int = 6
    ) -> tuple[str, list[dict[str, Any]], str]:
        from google import genai
        from google.genai import types

        api_key = self.get_api_key()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        client = genai.Client(api_key=api_key)
        model_name = self.get_model_name()
        declarations = _build_gemini_tool_declarations()
        tools = types.Tool(function_declarations=declarations)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[tools],
            temperature=0.3,
        )

        full_prompt = prompt if not context_note else f"{context_note}\n\nUser request:\n{prompt}"
        contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=full_prompt)])]
        tool_trace: list[dict[str, Any]] = []
        step_counter = 1

        for _ in range(max_turns):
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                text = (response.text or "").strip()
                if not text:
                    text = "I completed the tool analysis, but the model returned no narrative text."
                return text, tool_trace, model_name

            # Append model's tool-call turn
            candidate_content = response.candidates[0].content if response.candidates else None
            if candidate_content:
                contents.append(candidate_content)

            # Execute every requested tool and collect FunctionResponse parts
            response_parts = []
            for fc in function_calls:
                fc_name = fc.name
                fc_args = dict(fc.args) if fc.args else {}
                result, trace_entry = self.execute_tool(fc_name, fc_args, step_counter)
                step_counter += 1
                tool_trace.append(trace_entry)
                response_parts.append(
                    types.Part.from_function_response(
                        name=fc_name,
                        response={"result": result},
                    )
                )

            contents.append(types.Content(role="user", parts=response_parts))

        return (
            "Reached maximum agent reasoning steps. Please inspect the executed tool trace for calculated values.",
            tool_trace,
            model_name,
        )

    # ── High-Level Entrypoints ─────────────────────────────────────────────
    def run_match_strategy(self, match_inputs: dict[str, Any]) -> dict[str, Any]:
        """Analyze a match situation with genuine tool calls + strategic synthesis."""
        # Always compute baseline authoritative analysis via tool execution first
        analysis_args = {
            "match_format": match_inputs["match_format"],
            "batting_team": match_inputs["batting_team"],
            "bowling_team": match_inputs["bowling_team"],
            "current_score": match_inputs["current_score"],
            "wickets_lost": match_inputs["wickets_lost"],
            "overs_completed": match_inputs["overs_completed"],
            "balls_completed": match_inputs.get("balls_completed", 0),
            "target_score": match_inputs.get("target_score"),
            "innings_number": match_inputs.get("innings_number", 1),
            "overs_remaining_override": match_inputs.get("overs_remaining_override"),
        }

        analysis, base_trace = self.execute_tool("analyze_match_situation", analysis_args, 1)
        if base_trace["status"] == "error":
            raise CricketValidationError(analysis["error"])

        tool_trace = [base_trace]
        sim_result = None
        if (
            analysis.get("target_score") is not None
            and analysis.get("runs_remaining", 0) > 0
            and analysis.get("balls_remaining")
            and analysis["balls_remaining"] > 0
            and analysis["wickets_remaining"] > 0
        ):
            sim_args = {
                "runs_required": analysis["runs_remaining"],
                "balls_remaining": analysis["balls_remaining"],
                "wickets_remaining": analysis["wickets_remaining"],
                "projected_scoring_rate": analysis["current_run_rate"] or analysis["format_par_run_rate"],
                "match_format": analysis["format_code"],
            }
            sim_result, sim_trace = self.execute_tool("simulate_match_scenarios", sim_args, 2)
            tool_trace.append(sim_trace)

        # Attempt Gemini strategy synthesis with tool access
        api_key = self.get_api_key()
        if api_key:
            try:
                prompt = (
                    f"Provide a sharp, tactical match strategy report for this {analysis['match_format']} situation: "
                    f"{analysis['batting_team']} {analysis['current_score']}/{analysis['wickets_lost']} in {analysis['overs_notation']} overs "
                    f"against {analysis['bowling_team']} (Innings {analysis['innings_number']})"
                    + (f", chasing target {analysis['target_score']}." if analysis.get("target_score") else " (setting total / no target).")
                    + "\nUse `calculate_run_rate`, `calculate_required_run_rate`, or `simulate_match_scenarios` if you want to verify any specific sub-calculation, then give concrete batting and bowling recommendations."
                )
                context_note = (
                    "Pre-executed CricketIQ tool outputs (already verified):\n"
                    + json.dumps({"analysis": analysis, "simulation": sim_result}, indent=2)
                )
                ai_text, gemini_trace, model_name = self._run_gemini_loop(prompt, context_note=context_note)
                for idx, entry in enumerate(gemini_trace, start=len(tool_trace) + 1):
                    entry["step"] = idx
                    tool_trace.append(entry)
                return {
                    "analysis": analysis,
                    "simulation": sim_result,
                    "ai_response": ai_text,
                    "agent_mode": "gemini_live",
                    "model": model_name,
                    "fallback_reason": None,
                    "tool_trace": tool_trace,
                }
            except Exception as exc:
                fallback_reason = f"Gemini API error ({type(exc).__name__}): {exc}"
        else:
            fallback_reason = "GEMINI_API_KEY is not configured in .env; running local deterministic tool-agent fallback."

        # Safe fallback: still grounded strictly in the real tool outputs above
        ai_text = self._build_fallback_match_strategy(analysis, sim_result, fallback_reason)
        return {
            "analysis": analysis,
            "simulation": sim_result,
            "ai_response": ai_text,
            "agent_mode": "deterministic_fallback",
            "model": "local-tool-orchestrator",
            "fallback_reason": fallback_reason,
            "tool_trace": tool_trace,
        }

    def ask_question(
        self, question: str, match_context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Handle Ask CricketIQ chat queries using genuine tool selection & execution."""
        clean_q = (question or "").strip()
        if not clean_q:
            raise CricketValidationError("Please enter a cricket question.")

        context_note = None
        if match_context:
            context_note = (
                "Current match workspace context supplied by user:\n"
                + json.dumps(match_context, indent=2)
            )

        api_key = self.get_api_key()
        if api_key:
            try:
                ai_text, tool_trace, model_name = self._run_gemini_loop(clean_q, context_note=context_note)
                return {
                    "answer": ai_text,
                    "agent_mode": "gemini_live",
                    "model": model_name,
                    "fallback_reason": None,
                    "tool_trace": tool_trace,
                }
            except Exception as exc:
                fallback_reason = f"Gemini API error ({type(exc).__name__}): {exc}"
        else:
            fallback_reason = "GEMINI_API_KEY is not configured in .env; running local deterministic tool-agent fallback."

        answer, trace = self._run_fallback_chat(clean_q, match_context, fallback_reason)
        return {
            "answer": answer,
            "agent_mode": "deterministic_fallback",
            "model": "local-tool-orchestrator",
            "fallback_reason": fallback_reason,
            "tool_trace": trace,
        }

    # ── Deterministic Fallback Synthesis (100% tool-grounded) ──────────────
    def _build_fallback_match_strategy(
        self, analysis: dict[str, Any], sim: dict[str, Any] | None, reason: str
    ) -> str:
        lines = [
            f"### Situation Verdict ({analysis['match_format']} — {analysis['match_phase']})",
            f"**{analysis['batting_team']}** are **{analysis['current_score']}/{analysis['wickets_lost']}** after **{analysis['overs_notation']} overs** against **{analysis['bowling_team']}**.",
            f"- Current Run Rate (CRR): **{analysis['current_run_rate']:.2f} RPO** (Format Par Reference: {analysis['format_par_run_rate']:.2f})",
            f"- Wickets Remaining: **{analysis['wickets_remaining']}** | Pressure Level: **{analysis['pressure_level']}** | Advantage: **{analysis['advantage_team']}**",
        ]

        if analysis.get("target_score") is not None:
            rrr_disp = f"{analysis['required_run_rate']:.2f} RPO" if analysis.get("required_run_rate") is not None else "N/A"
            lines.append(
                f"- Target: **{analysis['target_score']}** | Need **{analysis['runs_remaining']} runs** from **{analysis['balls_remaining']} balls** ({analysis['overs_remaining']} overs) | Required Run Rate (RRR): **{rrr_disp}**"
            )
            if analysis.get("pressure_gap") is not None:
                gap = analysis["pressure_gap"]
                relation = "above" if gap > 0 else "below"
                lines.append(f"- Rate Gap: RRR is **{abs(gap):.2f} RPO {relation}** CRR.")
        elif analysis.get("projected_final_score") is not None:
            lines.append(
                f"- Linear Run-Rate Projection (Estimate): **~{analysis['projected_final_score']}** runs."
            )

        lines.append("\n### Recommended Strategy")
        for sig in analysis["strategic_signals"]:
            lines.append(f"- {sig}")

        if analysis.get("required_run_rate") is not None and analysis.get("balls_remaining", 0) > 0:
            lines.append(
                f"- **Batting Plan**: Break the remaining {analysis['overs_remaining']} overs into micro-blocks targeting at least {analysis['required_run_rate']:.2f} RPO. Rotate strike against disciplined lines and punish loose lengths."
            )
            lines.append(
                f"- **Bowling Plan ({analysis['bowling_team']})**: Restrict boundaries by attacking the stumps/wide yorker channels depending on the phase ({analysis['match_phase']}). Taking 1–2 quick wickets shifts pressure sharply."
            )
        else:
            lines.append(
                f"- **Batting Plan**: Build partnerships with {analysis['wickets_remaining']} wickets intact, maintaining tempo near or above {analysis['format_par_run_rate']:.2f} RPO."
            )
            lines.append(
                f"- **Bowling Plan ({analysis['bowling_team']})**: Target dot-ball streaks and force batters off strike to stall momentum."
            )

        if sim and sim.get("scenarios"):
            lines.append("\n### Scenario Comparison Summary *(ESTIMATES ONLY — not guaranteed predictions)*")
            for sc in sim["scenarios"]:
                lines.append(
                    f"- **{sc['scenario_name']}** ({sc['run_rate']:.2f} RPO): {sc['projected_runs']} projected runs — {sc['outcome']} ({sc['verdict']})"
                )

        lines.append(
            f"\n> *Note: Running in **local calculation-agent fallback mode** ({reason}). Core cricket tools executed genuinely. Add `GEMINI_API_KEY` to `.env` to enable live Gemini narrative reasoning.*"
        )
        return "\n".join(lines)

    def _run_fallback_chat(
        self, question: str, match_context: dict[str, Any] | None, reason: str
    ) -> tuple[str, list[dict[str, Any]]]:
        q_low = question.lower()
        trace: list[dict[str, Any]] = []
        step = 1
        blocks: list[str] = []

        # Pattern 1: Batting strike rate
        sr_match = re.search(
            r"(?:strike\s*rate|\bsr\b).*?(\d+)\s*(?:runs?)?\s*(?:off|in|from|/)\s*(\d+)",
            q_low,
        )
        if sr_match:
            runs, balls = int(sr_match.group(1)), int(sr_match.group(2))
            res, tr = self.execute_tool(
                "calculate_batting_strike_rate",
                {"runs": runs, "balls_faced": balls},
                step,
            )
            step += 1
            trace.append(tr)
            if "error" not in res:
                blocks.append(
                    f"**Batting Strike Rate**: {runs} runs off {balls} balls = **{res['strike_rate']:.2f}**."
                )

        # Pattern 2: Bowling economy. Economy may appear before OR after the figures.
        economy_requested = bool(re.search(r"\becon(?:omy)?\b", q_low))
        econ_match = (
            re.search(
                r"\b(\d+)\s*(?:runs?)?\s*(?:in|off|from)\s*"
                r"(\d+)(?:\.([0-5]))?\s*overs?\b",
                q_low,
            )
            if economy_requested
            else None
        )
        if econ_match:
            runs_c = int(econ_match.group(1))
            ov = int(econ_match.group(2))
            bl = int(econ_match.group(3) or 0)
            res, tr = self.execute_tool(
                "calculate_bowling_economy",
                {
                    "runs_conceded": runs_c,
                    "overs_completed": ov,
                    "balls_completed": bl,
                },
                step,
            )
            step += 1
            trace.append(tr)
            if "error" not in res:
                blocks.append(
                    f"**Bowling Economy**: {runs_c} runs in {res['overs_notation']} overs = **{res['economy_rate']:.2f} RPO**."
                )

        # Pattern 3: Required run rate
        rrr_match = re.search(
            r"(?:need(?:s|ed)?|requir(?:e|ed)|rrr|chase).*?"
            r"(\d+)\s*(?:runs?)?\s*(?:off|in|from)\s*"
            r"(\d+)\s*(?:balls?|deliveries?)",
            q_low,
        )
        if rrr_match:
            r_rem, b_rem = int(rrr_match.group(1)), int(rrr_match.group(2))
            res, tr = self.execute_tool(
                "calculate_required_run_rate",
                {"runs_remaining": r_rem, "balls_remaining": b_rem},
                step,
            )
            step += 1
            trace.append(tr)
            if "error" not in res:
                blocks.append(
                    f"**Required Run Rate**: {r_rem} needed from {b_rem} balls "
                    f"({res['overs_remaining']} overs) = **{res['required_run_rate']} RPO** ({res['difficulty']})."
                )
                sim_res, sim_tr = self.execute_tool(
                    "simulate_match_scenarios",
                    {
                        "runs_required": r_rem,
                        "balls_remaining": b_rem,
                        "wickets_remaining": 5,
                        "projected_scoring_rate": res["required_run_rate"] or 8.0,
                        "match_format": "ODI" if b_rem > 120 else "T20",
                    },
                    step,
                )
                step += 1
                trace.append(sim_tr)
                if "error" not in sim_res:
                    blocks.append(
                        "**Scenario Estimate** *(assuming 5 wickets remaining; NOT guaranteed)*:\n"
                        + "\n".join(
                            f"- {s['scenario_name']} ({s['run_rate']} RPO): {s['outcome']}"
                            for s in sim_res["scenarios"]
                        )
                    )

        # Pattern 4: Current run rate
        crr_match = re.search(
            r"(?:run\s*rate|crr).*?(\d+)\s*(?:runs?)?\s*"
            r"(?:in|off|from)\s*(\d+)(?:\.([0-5]))?\s*overs?",
            q_low,
        )
        if crr_match and not rrr_match:
            runs_val = int(crr_match.group(1))
            ov = int(crr_match.group(2))
            bl = int(crr_match.group(3) or 0)
            res, tr = self.execute_tool(
                "calculate_run_rate",
                {
                    "runs": runs_val,
                    "overs_completed": ov,
                    "balls_completed": bl,
                },
                step,
            )
            step += 1
            trace.append(tr)
            if "error" not in res:
                blocks.append(
                    f"**Current Run Rate**: {runs_val} runs in {res['overs_notation']} overs = **{res['run_rate']:.2f} RPO**."
                )

        # Pattern 5: Compare saved players
        if "compare" in q_low or " vs " in q_low:
            all_players = self.db.list_players()
            mentioned = []
            seen_names: set[str] = set()
            for p in all_players:
                pname = p["name"].lower()
                last = pname.split()[-1]
                if (
                    pname in q_low
                    or (
                        len(last) >= 4
                        and re.search(rf"\b{re.escape(last)}\b", q_low)
                    )
                ) and p["name"] not in seen_names:
                    mentioned.append(p["name"])
                    seen_names.add(p["name"])
            if len(mentioned) >= 2:
                res, tr = self.execute_tool(
                    "compare_players",
                    {
                        "player_names": mentioned[:3],
                        "metric_focus": (
                            "bowling" if "bowl" in q_low
                            else "batting" if "bat" in q_low
                            else "overall"
                        ),
                    },
                    step,
                )
                step += 1
                trace.append(tr)
                if "error" not in res:
                    blocks.append(
                        "**Player Comparison** *(based on stored stats; sample records clearly marked)*:\n"
                        + "\n".join(f"- {ins}" for ins in res["insights"])
                    )

        # Pattern 6: List saved players / squad
        if not blocks and any(
            k in q_low for k in ["player", "squad", "stat", "database", "sample", "who"]
        ):
            res, tr = self.execute_tool("list_saved_players", {}, step)
            step += 1
            trace.append(tr)
            if "error" not in res:
                sample_list = ", ".join(
                    f"{p['name']} ({p['format']}, {p['team']})"
                    for p in res["players"][:8]
                )
                blocks.append(
                    f"Found **{res['count']}** player records in CricketIQ SQLite "
                    f"(sample dataset included for demo): {sample_list}."
                )

        # Pattern 7: Use active match context only when no specific tool matched
        if (
            not blocks
            and match_context
            and all(
                k in match_context
                for k in ["match_format", "current_score", "overs_completed"]
            )
        ):
            res, tr = self.execute_tool(
                "analyze_match_situation", match_context, step
            )
            step += 1
            trace.append(tr)
            if "error" not in res:
                blocks.append(
                    f"Using your active match context (**{res['batting_team']} "
                    f"{res['current_score']}/{res['wickets_lost']} in "
                    f"{res['overs_notation']}**): CRR **{res['current_run_rate']:.2f}**, "
                    f"Advantage: **{res['advantage_team']}**.\n"
                    + "\n".join(
                        f"- {s}" for s in res["strategic_signals"]
                    )
                )

        if not blocks:
            blocks.append(
                "I can run cricket calculations even without a Gemini API key! Try asking:\n"
                '- *"We need 54 runs off 30 balls — what is the required run rate?"*\n'
                '- *"Calculate strike rate for 78 off 46 balls"*\n'
                '- *"What is the bowling economy for 31 runs in 3.4 overs?"*\n'
                '- *"Compare Virat Kohli and Suryakumar Yadav"*\n'
                '- *"Show saved players in the database"*'
            )

        blocks.append(
            f"\n> *Mode: **local deterministic tool-agent fallback** ({reason}). "
            "Add `GEMINI_API_KEY` in `.env` for full conversational Gemini reasoning.*"
        )
        return "\n\n".join(blocks), trace
