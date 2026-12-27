
"""CricketIQ AI Strategy Agent — Gemini Function-Calling Orchestrator.

Implements a genuine multi-step agent loop using the official google-genai SDK.
Falls back safely to deterministic tool execution when Gemini is unavailable.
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
    simulate_match_scenarios,
)
from database import Database



SYSTEM_INSTRUCTION = """You are CricketIQ, an AI Cricket Strategy and Match Analyst Agent for T20, ODI, and Test cricket.

CORE RULES:

1. TOOL USAGE
- Use the provided cricket tools whenever a calculation, match analysis, player comparison, or scenario simulation is required.
- Never calculate tool-supported metrics by guessing.
- Use only the actual tool outputs when reporting calculated values.
- Never claim a tool was executed unless it appears in the tool execution results.

2. STRICT FACTUAL GROUNDING
- Never invent scores, wickets, overs, player statistics, match results, venue conditions, pitch conditions, or historical records.
- Never assume the match format unless the user provides it or reliable match context supplies it.
- Never assume the number of wickets remaining, balls remaining, innings, or target.
- Never assume a venue's par score or claim a run rate is high or low without sufficient format and match context.
- If information is missing, clearly state what is unknown.
- Do not silently fill missing information with assumptions.

3. CALCULATION QUESTIONS
- For a simple calculation question, provide the calculated result and a brief explanation of the formula.
- Do not add unrelated match strategy, batting advice, bowling advice, or match predictions.
- Example: If asked for bowling economy, return the economy rate and calculation only.
- Do not describe a bowling performance as good or bad without sufficient context.

4. MATCH STRATEGY QUESTIONS
- Give tactical recommendations only when the user asks for strategy or match analysis.
- Base every recommendation on the supplied match information and verified tool outputs.
- Clearly distinguish facts from tactical suggestions.
- Explain uncertainty when important match information is missing.
- Never present estimates as guaranteed outcomes.

5. PLAYER DATA
- Use saved database records for player comparisons and statistics.
- Clearly identify demonstration sample data.
- Never describe sample data as live or verified current statistics.

6. SCENARIO SIMULATIONS
- Clearly label simulation results as mathematical estimates, not guaranteed predictions.
- State the assumptions used in the simulation.
- Do not invent missing inputs.

7. RESPONSE STYLE
- Be concise, analytical, and accurate.
- Answer the exact question first.
- For match strategy reports, use:
  - Situation Verdict
  - Recommended Strategy
  - Why This Works
  - Key Risks & Watchouts
- Do not force this structure onto simple calculation or general knowledge questions.
- Avoid hype, unsupported claims, and unnecessary explanations.
"""


def _build_gemini_tool_declarations() -> list[dict[str, Any]]:
    """Explicit JSON schemas for all callable CricketIQ tools."""

    return [
        {
            "name": "calculate_run_rate",
            "description": "Calculate current run rate given total runs, complete overs, and extra balls.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs": {"type": "INTEGER"},
                    "overs_completed": {"type": "INTEGER"},
                    "balls_completed": {"type": "INTEGER"},
                },
                "required": ["runs", "overs_completed"],
            },
        },
        {
            "name": "calculate_required_run_rate",
            "description": "Calculate required run rate using runs remaining and legal balls remaining.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs_remaining": {"type": "INTEGER"},
                    "balls_remaining": {"type": "INTEGER"},
                },
                "required": ["runs_remaining", "balls_remaining"],
            },
        },
        {
            "name": "calculate_batting_strike_rate",
            "description": "Calculate batting strike rate.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs": {"type": "INTEGER"},
                    "balls_faced": {"type": "INTEGER"},
                },
                "required": ["runs", "balls_faced"],
            },
        },
        {
            "name": "calculate_bowling_economy",
            "description": "Calculate bowling economy using completed overs and extra balls.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs_conceded": {"type": "INTEGER"},
                    "overs_completed": {"type": "INTEGER"},
                    "balls_completed": {"type": "INTEGER"},
                },
                "required": ["runs_conceded", "overs_completed"],
            },
        },
        {
            "name": "analyze_match_situation",
            "description": "Perform format-aware match analysis for T20, ODI, or Test cricket.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "match_format": {"type": "STRING"},
                    "batting_team": {"type": "STRING"},
                    "bowling_team": {"type": "STRING"},
                    "current_score": {"type": "INTEGER"},
                    "wickets_lost": {"type": "INTEGER"},
                    "overs_completed": {"type": "INTEGER"},
                    "balls_completed": {"type": "INTEGER"},
                    "target_score": {"type": "INTEGER"},
                    "innings_number": {"type": "INTEGER"},
                    "overs_remaining_override": {"type": "NUMBER"},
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
            "description": "Compare saved database players using stored statistics.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "player_names": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                    },
                    "metric_focus": {"type": "STRING"},
                },
                "required": ["player_names"],
            },
        },
        {
            "name": "simulate_match_scenarios",
            "description": "Simulate scoring-rate scenarios for a chase. Results are estimates.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "runs_required": {"type": "INTEGER"},
                    "balls_remaining": {"type": "INTEGER"},
                    "wickets_remaining": {"type": "INTEGER"},
                    "projected_scoring_rate": {"type": "NUMBER"},
                    "match_format": {"type": "STRING"},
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
            "description": "Retrieve players stored in the CricketIQ SQLite database.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "match_format": {"type": "STRING"},
                    "team": {"type": "STRING"},
                },
            },
        },
    ]


class CricketStrategyAgent:
    """Orchestrates Gemini tool calling with transparent trace and safe fallback."""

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

    # STATUS AND CONFIGURATION

    def get_api_key(self) -> str | None:
        raw = os.environ.get("GEMINI_API_KEY", "").strip()

        if (
            not raw
            or raw.lower().startswith("your_gemini")
            or raw == "replace_me"
        ):
            return None

        return raw

    def get_model_name(self) -> str:
        default_model = "gemini-3.5-flash-lite"

        return (
            os.environ.get("GEMINI_MODEL", default_model).strip()
            or default_model
        )

    def get_status(self) -> dict[str, Any]:
        has_key = self.get_api_key() is not None

        return {
            "gemini_configured": has_key,
            "model": self.get_model_name(),
            "mode": (
                "gemini_configured"
                if has_key
                else "deterministic_fallback"
            ),
            "available_tools": list(self.tool_registry.keys()),
        }

    # TOOL WRAPPERS

    def _tool_calculate_run_rate(self, **kwargs: Any) -> dict[str, Any]:
        return calculate_run_rate(
            runs=kwargs.get("runs", 0),
            overs_completed=kwargs.get("overs_completed", 0),
            balls_completed=kwargs.get("balls_completed", 0),
        )

    def _tool_calculate_required_run_rate(
        self, **kwargs: Any
    ) -> dict[str, Any]:
        return calculate_required_run_rate(
            runs_remaining=kwargs.get("runs_remaining", 0),
            balls_remaining=kwargs.get("balls_remaining", 0),
        )

    def _tool_calculate_batting_strike_rate(
        self, **kwargs: Any
    ) -> dict[str, Any]:
        return calculate_batting_strike_rate(
            runs=kwargs.get("runs", 0),
            balls_faced=kwargs.get("balls_faced", 0),
        )

    def _tool_calculate_bowling_economy(
        self, **kwargs: Any
    ) -> dict[str, Any]:
        return calculate_bowling_economy(
            runs_conceded=kwargs.get("runs_conceded", 0),
            overs_completed=kwargs.get("overs_completed", 0),
            balls_completed=kwargs.get("balls_completed", 0),
        )

    def _tool_analyze_match_situation(
        self, **kwargs: Any
    ) -> dict[str, Any]:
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

    def _tool_compare_players_by_name(
        self, **kwargs: Any
    ) -> dict[str, Any]:
        names = kwargs.get("player_names") or []
        focus = kwargs.get("metric_focus", "overall")

        if not isinstance(names, list) or len(names) < 2:
            raise CricketValidationError(
                "Provide at least 2 player names to compare."
            )

        all_players = self.db.list_players()
        matched: list[dict[str, Any]] = []
        missing: list[str] = []

        for raw_name in names:
            needle = str(raw_name).strip().lower()

            found = next(
                (
                    player
                    for player in all_players
                    if needle and needle in player["name"].lower()
                ),
                None,
            )

            if found:
                matched.append(found)
            else:
                missing.append(str(raw_name))

        if len(matched) < 2:
            return {
                "tool": "compare_players",
                "error": (
                    "Could not find at least 2 matching saved players. "
                    f"Missing: {missing}. "
                    f"Available players include: "
                    f"{[p['name'] for p in all_players[:10]]}"
                ),
            }

        return compare_players(matched, metric_focus=focus)

    def _tool_simulate_match_scenarios(
        self, **kwargs: Any
    ) -> dict[str, Any]:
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
            "note": (
                "Players flagged is_sample=True are demonstration sample data, "
                "not live stats."
            ),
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

    # TOOL EXECUTION AND TRACE

    def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        step: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:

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

            if not isinstance(res, dict):
                res = {"result": res}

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

    # GEMINI MULTI-TURN FUNCTION-CALLING LOOP

    def _run_gemini_loop(
        self,
        prompt: str,
        context_note: str | None = None,
        max_turns: int = 6,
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

        full_prompt = (
            prompt
            if not context_note
            else f"{context_note}\n\nUser request:\n{prompt}"
        )

        contents: list[Any] = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=full_prompt)],
            )
        ]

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
                response_text = (response.text or "").strip()

                if not response_text:
                    response_text = (
                        "I completed the tool analysis, but the model "
                        "returned no narrative text."
                    )

                return response_text, tool_trace, model_name

            candidate_content = (
                response.candidates[0].content
                if response.candidates
                else None
            )

            if candidate_content:
                contents.append(candidate_content)

            response_parts = []

            for fc in function_calls:
                fc_name = fc.name
                fc_args = dict(fc.args) if fc.args else {}

                result, trace_entry = self.execute_tool(
                    fc_name,
                    fc_args,
                    step_counter,
                )

                step_counter += 1
                tool_trace.append(trace_entry)

                response_parts.append(
                    types.Part.from_function_response(
                        name=fc_name,
                        response={"result": result},
                    )
                )

            contents.append(
                types.Content(
                    role="user",
                    parts=response_parts,
                )
            )

        return (
            "Reached maximum agent reasoning steps. "
            "Please inspect the executed tool trace for calculated values.",
            tool_trace,
            model_name,
        )

    # HIGH-LEVEL MATCH STRATEGY

    def run_match_strategy(
        self,
        match_inputs: dict[str, Any],
    ) -> dict[str, Any]:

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
            "overs_remaining_override": match_inputs.get(
                "overs_remaining_override"
            ),
        }

        analysis, base_trace = self.execute_tool(
            "analyze_match_situation",
            analysis_args,
            1,
        )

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
                "projected_scoring_rate": (
                    analysis["current_run_rate"]
                    or analysis["format_par_run_rate"]
                ),
                "match_format": analysis["format_code"],
            }

            sim_result, sim_trace = self.execute_tool(
                "simulate_match_scenarios",
                sim_args,
                2,
            )

            tool_trace.append(sim_trace)

        api_key = self.get_api_key()

        if api_key:
            try:
                prompt = (
                    f"Provide a sharp, tactical match strategy report for "
                    f"this {analysis['match_format']} situation: "
                    f"{analysis['batting_team']} "
                    f"{analysis['current_score']}/{analysis['wickets_lost']} "
                    f"in {analysis['overs_notation']} overs against "
                    f"{analysis['bowling_team']} "
                    f"(Innings {analysis['innings_number']})"
                    + (
                        f", chasing target {analysis['target_score']}."
                        if analysis.get("target_score")
                        else " (setting total / no target)."
                    )
                    + "\nUse the available cricket tools if needed, "
                    "then give concrete batting and bowling recommendations."
                )

                context_note = (
                    "Pre-executed CricketIQ tool outputs (already verified):\n"
                    + json.dumps(
                        {
                            "analysis": analysis,
                            "simulation": sim_result,
                        },
                        indent=2,
                    )
                )

                ai_text, gemini_trace, model_name = self._run_gemini_loop(
                    prompt,
                    context_note=context_note,
                )

                for idx, entry in enumerate(
                    gemini_trace,
                    start=len(tool_trace) + 1,
                ):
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
                fallback_reason = (
                    f"Gemini API error ({type(exc).__name__}): {exc}"
                )

        else:
            fallback_reason = (
                "GEMINI_API_KEY is not configured in .env; "
                "running local deterministic tool-agent fallback."
            )

        ai_text = self._build_fallback_match_strategy(
            analysis,
            sim_result,
            fallback_reason,
        )

        return {
            "analysis": analysis,
            "simulation": sim_result,
            "ai_response": ai_text,
            "agent_mode": "deterministic_fallback",
            "model": "local-tool-orchestrator",
            "fallback_reason": fallback_reason,
            "tool_trace": tool_trace,
        }

    # ASK CRICKETIQ

    def ask_question(
        self,
        question: str,
        match_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:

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
                ai_text, tool_trace, model_name = self._run_gemini_loop(
                    clean_q,
                    context_note=context_note,
                )

                return {
                    "answer": ai_text,
                    "agent_mode": "gemini_live",
                    "model": model_name,
                    "fallback_reason": None,
                    "tool_trace": tool_trace,
                }

            except Exception as exc:
                fallback_reason = (
                    f"Gemini API error ({type(exc).__name__}): {exc}"
                )

        else:
            fallback_reason = (
                "GEMINI_API_KEY is not configured in .env; "
                "running local deterministic tool-agent fallback."
            )

        answer, trace = self._run_fallback_chat(
            clean_q,
            match_context,
            fallback_reason,
        )

        return {
            "answer": answer,
            "agent_mode": "deterministic_fallback",
            "model": "local-tool-orchestrator",
            "fallback_reason": fallback_reason,
            "tool_trace": trace,
        }

    # DETERMINISTIC FALLBACK MATCH STRATEGY

    def _build_fallback_match_strategy(
        self,
        analysis: dict[str, Any],
        sim: dict[str, Any] | None,
        reason: str,
    ) -> str:

        lines = [
            (
                f"### Situation Verdict "
                f"({analysis['match_format']} — {analysis['match_phase']})"
            ),
            (
                f"**{analysis['batting_team']}** are "
                f"**{analysis['current_score']}/{analysis['wickets_lost']}** "
                f"after **{analysis['overs_notation']} overs** against "
                f"**{analysis['bowling_team']}**."
            ),
            (
                f"- Current Run Rate (CRR): "
                f"**{analysis['current_run_rate']:.2f} RPO** "
                f"(Format Par Reference: "
                f"{analysis['format_par_run_rate']:.2f})"
            ),
            (
                f"- Wickets Remaining: **{analysis['wickets_remaining']}** "
                f"| Pressure Level: **{analysis['pressure_level']}** "
                f"| Advantage: **{analysis['advantage_team']}**"
            ),
        ]

        if analysis.get("target_score") is not None:
            rrr_disp = (
                f"{analysis['required_run_rate']:.2f} RPO"
                if analysis.get("required_run_rate") is not None
                else "N/A"
            )

            lines.append(
                f"- Target: **{analysis['target_score']}** "
                f"| Need **{analysis['runs_remaining']} runs** from "
                f"**{analysis['balls_remaining']} balls** "
                f"({analysis['overs_remaining']} overs) "
                f"| Required Run Rate (RRR): **{rrr_disp}**"
            )

            if analysis.get("pressure_gap") is not None:
                gap = analysis["pressure_gap"]
                relation = "above" if gap > 0 else "below"

                lines.append(
                    f"- Rate Gap: RRR is **{abs(gap):.2f} RPO "
                    f"{relation}** CRR."
                )

        elif analysis.get("projected_final_score") is not None:
            lines.append(
                f"- Linear Run-Rate Projection (Estimate): "
                f"**~{analysis['projected_final_score']}** runs."
            )

        lines.append("\n### Recommended Strategy")

        for signal in analysis["strategic_signals"]:
            lines.append(f"- {signal}")

        if (
            analysis.get("required_run_rate") is not None
            and analysis.get("balls_remaining", 0) > 0
        ):
            lines.append(
                f"- **Batting Plan**: Break the remaining "
                f"{analysis['overs_remaining']} overs into micro-blocks "
                f"targeting at least "
                f"{analysis['required_run_rate']:.2f} RPO. "
                "Rotate strike and punish loose deliveries."
            )

            lines.append(
                f"- **Bowling Plan ({analysis['bowling_team']})**: "
                "Restrict boundaries and target dot-ball streaks."
            )

        else:
            lines.append(
                f"- **Batting Plan**: Build partnerships with "
                f"{analysis['wickets_remaining']} wickets intact, "
                f"maintaining tempo near or above "
                f"{analysis['format_par_run_rate']:.2f} RPO."
            )

            lines.append(
                f"- **Bowling Plan ({analysis['bowling_team']})**: "
                "Target dot-ball streaks and force batters off strike."
            )

        if sim and sim.get("scenarios"):
            lines.append(
                "\n### Scenario Comparison Summary "
                "*(ESTIMATES ONLY — not guaranteed predictions)*"
            )

            for scenario in sim["scenarios"]:
                lines.append(
                    f"- **{scenario['scenario_name']}** "
                    f"({scenario['run_rate']:.2f} RPO): "
                    f"{scenario['projected_runs']} projected runs — "
                    f"{scenario['outcome']} ({scenario['verdict']})"
                )

        lines.append(
            "\n> *Note: Running in local calculation-agent fallback mode "
            f"({reason}). Core cricket tools executed genuinely. "
            "Add GEMINI_API_KEY to .env to enable Gemini reasoning.*"
        )

        return "\n".join(lines)

    # DETERMINISTIC FALLBACK CHAT

    def _run_fallback_chat(
        self,
        question: str,
        match_context: dict[str, Any] | None,
        reason: str,
    ) -> tuple[str, list[dict[str, Any]]]:

        q_low = question.lower()
        trace: list[dict[str, Any]] = []
        step = 1
        blocks: list[str] = []

        # Pattern 1: Batting strike rate

        sr_match = re.search(
            r"(?:strike\s*rate|\bsr\b).*?(\d+)\s*(?:runs?)?\s*"
            r"(?:off|in|from|/)\s*(\d+)",
            q_low,
        )

        if sr_match:
            runs = int(sr_match.group(1))
            balls = int(sr_match.group(2))

            res, tr = self.execute_tool(
                "calculate_batting_strike_rate",
                {
                    "runs": runs,
                    "balls_faced": balls,
                },
                step,
            )

            step += 1
            trace.append(tr)

            if "error" not in res:
                blocks.append(
                    f"**Batting Strike Rate**: {runs} runs off {balls} "
                    f"balls = **{res['strike_rate']:.2f}**."
                )

        # Pattern 2: Bowling economy

        economy_requested = bool(
            re.search(r"\becon(?:omy)?\b", q_low)
        )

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
            overs = int(econ_match.group(2))
            balls = int(econ_match.group(3) or 0)

            res, tr = self.execute_tool(
                "calculate_bowling_economy",
                {
                    "runs_conceded": runs_c,
                    "overs_completed": overs,
                    "balls_completed": balls,
                },
                step,
            )

            step += 1
            trace.append(tr)

            if "error" not in res:
                blocks.append(
                    f"**Bowling Economy**: {runs_c} runs in "
                    f"{res['overs_notation']} overs = "
                    f"**{res['economy_rate']:.2f} RPO**."
                )

        # Pattern 3: Required run rate

        rrr_match = re.search(
            r"(?:need(?:s|ed)?|requir(?:e|ed)|rrr|chase).*?"
            r"(\d+)\s*(?:runs?)?\s*(?:off|in|from)\s*"
            r"(\d+)\s*(?:balls?|deliveries?)",
            q_low,
        )

        if rrr_match:
            runs_remaining = int(rrr_match.group(1))
            balls_remaining = int(rrr_match.group(2))

            res, tr = self.execute_tool(
                "calculate_required_run_rate",
                {
                    "runs_remaining": runs_remaining,
                    "balls_remaining": balls_remaining,
                },
                step,
            )

            step += 1
            trace.append(tr)

            if "error" not in res:
                blocks.append(
                    f"**Required Run Rate**: {runs_remaining} runs needed "
                    f"from {balls_remaining} balls "
                    f"({res['overs_remaining']} overs) = "
                    f"**{res['required_run_rate']:.2f} RPO**."
                )

        # Pattern 4: Current run rate

        crr_match = re.search(
            r"(?:run\s*rate|crr).*?(\d+)\s*(?:runs?)?\s*"
            r"(?:in|off|from)\s*(\d+)(?:\.([0-5]))?\s*overs?",
            q_low,
        )

        if crr_match and not rrr_match:
            runs_val = int(crr_match.group(1))
            overs = int(crr_match.group(2))
            balls = int(crr_match.group(3) or 0)

            res, tr = self.execute_tool(
                "calculate_run_rate",
                {
                    "runs": runs_val,
                    "overs_completed": overs,
                    "balls_completed": balls,
                },
                step,
            )

            step += 1
            trace.append(tr)

            if "error" not in res:
                blocks.append(
                    f"**Current Run Rate**: {runs_val} runs in "
                    f"{res['overs_notation']} overs = "
                    f"**{res['run_rate']:.2f} RPO**."
                )

        # Pattern 5: Compare saved players

        if "compare" in q_low or " vs " in q_low:
            all_players = self.db.list_players()
            mentioned = []
            seen_names: set[str] = set()

            for player in all_players:
                player_name = player["name"].lower()
                last_name = player_name.split()[-1]

                if (
                    player_name in q_low
                    or (
                        len(last_name) >= 4
                        and re.search(
                            rf"\b{re.escape(last_name)}\b",
                            q_low,
                        )
                    )
                ) and player["name"] not in seen_names:
                    mentioned.append(player["name"])
                    seen_names.add(player["name"])

            if len(mentioned) >= 2:
                res, tr = self.execute_tool(
                    "compare_players",
                    {
                        "player_names": mentioned[:3],
                        "metric_focus": (
                            "bowling"
                            if "bowl" in q_low
                            else "batting"
                            if "bat" in q_low
                            else "overall"
                        ),
                    },
                    step,
                )

                step += 1
                trace.append(tr)

                if "error" not in res:
                    blocks.append(
                        "**Player Comparison** "
                        "*(based on stored stats; sample records marked)*:\n"
                        + "\n".join(
                            f"- {insight}"
                            for insight in res["insights"]
                        )
                    )

        # Pattern 6: List saved players

        if not blocks and any(
            keyword in q_low
            for keyword in [
                "player",
                "squad",
                "stat",
                "database",
                "sample",
                "who",
            ]
        ):
            res, tr = self.execute_tool(
                "list_saved_players",
                {},
                step,
            )

            step += 1
            trace.append(tr)

            if "error" not in res:
                sample_list = ", ".join(
                    f"{player['name']} ({player['format']}, "
                    f"{player['team']})"
                    for player in res["players"][:8]
                )

                blocks.append(
                    f"Found **{res['count']}** player records in "
                    f"CricketIQ SQLite (sample dataset included for demo): "
                    f"{sample_list}."
                )

        # Pattern 7: Active match context

        if (
            not blocks
            and match_context
            and all(
                key in match_context
                for key in [
                    "match_format",
                    "current_score",
                    "overs_completed",
                ]
            )
        ):
            res, tr = self.execute_tool(
                "analyze_match_situation",
                match_context,
                step,
            )

            step += 1
            trace.append(tr)

            if "error" not in res:
                blocks.append(
                    f"Using your active match context "
                    f"(**{res['batting_team']} "
                    f"{res['current_score']}/{res['wickets_lost']} in "
                    f"{res['overs_notation']}**): "
                    f"CRR **{res['current_run_rate']:.2f}**, "
                    f"Advantage: **{res['advantage_team']}**.\n"
                    + "\n".join(
                        f"- {signal}"
                        for signal in res["strategic_signals"]
                    )
                )

        # Default response

        if not blocks:
            blocks.append(
                "I can run cricket calculations even without a Gemini API key! "
                "Try asking:\n"
                '- "We need 54 runs off 30 balls — what is the required run rate?"\n'
                '- "Calculate strike rate for 78 off 46 balls"\n'
                '- "What is the bowling economy for 31 runs in 3.4 overs?"\n'
                '- "Compare Virat Kohli and Suryakumar Yadav"\n'
                '- "Show saved players in the database"'
            )

        blocks.append(
            f"\n> *Mode: local deterministic tool-agent fallback ({reason}). "
            "Add GEMINI_API_KEY in .env for full conversational Gemini reasoning.*"
        )

        return "\n\n".join(blocks), trace
