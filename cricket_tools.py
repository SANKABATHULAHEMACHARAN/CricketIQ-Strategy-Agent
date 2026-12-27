"""CricketIQ Core Analysis & Calculation Engine.

Provides validated, format-aware cricket calculations for T20, ODI, and Test
cricket. Every function in this module is pure, deterministic, and exposed as
a callable tool to the Gemini AI Strategy Agent.
"""

from __future__ import annotations

import math
from typing import Any

FORMAT_CONFIG: dict[str, dict[str, Any]] = {
    "T20": {
        "label": "T20",
        "max_overs": 20,
        "max_balls": 120,
        "max_wickets": 10,
        "max_innings": 2,
        "par_run_rate": 8.5,
        "powerplay_overs": 6,
        "death_overs_start": 16,
    },
    "ODI": {
        "label": "ODI",
        "max_overs": 50,
        "max_balls": 300,
        "max_wickets": 10,
        "max_innings": 2,
        "par_run_rate": 5.8,
        "powerplay_overs": 10,
        "death_overs_start": 40,
    },
    "TEST": {
        "label": "Test",
        "max_overs": 90,  # Standard daily allocation reference
        "max_balls": 540,  # 90 overs in a day
        "max_wickets": 10,
        "max_innings": 4,
        "par_run_rate": 3.4,
        "powerplay_overs": 0,
        "death_overs_start": 0,
    },
}


class CricketValidationError(ValueError):
    """Raised when user-supplied cricket inputs fail domain validation."""


def normalize_format(match_format: str) -> str:
    """Normalize and validate match format string to 'T20', 'ODI', or 'TEST'."""
    if not isinstance(match_format, str) or not match_format.strip():
        raise CricketValidationError("Match format is required (T20, ODI, or Test).")
    fmt = match_format.strip().upper()
    if fmt in {"T20", "T20I", "TWENTY20"}:
        return "T20"
    if fmt in {"ODI", "ONE DAY", "ONE-DAY", "50-OVER"}:
        return "ODI"
    if fmt in {"TEST", "TESTS", "TEST MATCH", "FIVE-DAY"}:
        return "TEST"
    raise CricketValidationError(
        f"Unsupported match format '{match_format}'. Choose T20, ODI, or Test."
    )


def _to_int(value: Any, name: str, allow_none: bool = False) -> int | None:
    if value is None or value == "":
        if allow_none:
            return None
        raise CricketValidationError(f"{name} is required.")
    if isinstance(value, bool):
        raise CricketValidationError(f"{name} must be a whole number.")
    try:
        if isinstance(value, float) and not value.is_integer():
            raise CricketValidationError(f"{name} must be a whole number.")
        return int(value)
    except (TypeError, ValueError) as exc:
        raise CricketValidationError(f"{name} must be a valid integer.") from exc


def _to_float(value: Any, name: str, allow_none: bool = False) -> float | None:
    if value is None or value == "":
        if allow_none:
            return None
        raise CricketValidationError(f"{name} is required.")
    if isinstance(value, bool):
        raise CricketValidationError(f"{name} must be a number.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise CricketValidationError(f"{name} must be a valid number.") from exc
    if not math.isfinite(num):
        raise CricketValidationError(f"{name} must be a finite number.")
    return num


def overs_to_balls(overs_completed: int, balls_completed: int = 0) -> int:
    """Convert completed overs and balls (0-5) into total legal deliveries."""
    ov = _to_int(overs_completed, "Overs completed")
    bl = _to_int(balls_completed, "Balls completed")
    if ov < 0:
        raise CricketValidationError("Overs completed cannot be negative.")
    if bl < 0 or bl > 5:
        raise CricketValidationError(
            "Balls completed within the current over must be between 0 and 5."
        )
    return ov * 6 + bl


def parse_overs_notation(overs_value: float | str) -> tuple[int, int]:
    """Parse cricket overs notation like 14.3 into (14, 3). Rejects .6-.9."""
    if isinstance(overs_value, str):
        text = overs_value.strip()
        if not text:
            raise CricketValidationError("Overs value cannot be empty.")
        if "." in text:
            parts = text.split(".")
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                raise CricketValidationError(f"Invalid overs notation '{overs_value}'.")
            ov = int(parts[0])
            ball_str = parts[1]
            if len(ball_str) > 1:
                raise CricketValidationError(
                    f"Invalid overs notation '{overs_value}'. Use single digit 0-5 after decimal (e.g. 12.4)."
                )
            bl = int(ball_str)
            if bl > 5:
                raise CricketValidationError(
                    f"Invalid overs notation '{overs_value}'. Balls in an over must be between 0 and 5."
                )
            return ov, bl
        return _to_int(text, "Overs"), 0

    num = _to_float(overs_value, "Overs")
    if num < 0:
        raise CricketValidationError("Overs cannot be negative.")
    ov = int(math.floor(num + 1e-9))
    remainder = round((num - ov) * 10)
    if abs((num - ov) * 10 - remainder) > 1e-3 or remainder < 0 or remainder > 5:
        raise CricketValidationError(
            f"Invalid overs notation '{overs_value}'. Decimal part must be a ball count from .0 to .5."
        )
    return ov, int(remainder)


def balls_to_overs_notation(balls: int) -> str:
    """Format total legal deliveries into cricket overs notation (e.g. 87 -> '14.3')."""
    if balls < 0:
        return "0.0"
    return f"{balls // 6}.{balls % 6}"


def calculate_run_rate(
    runs: int, overs_completed: int, balls_completed: int = 0
) -> dict[str, Any]:
    """Calculate the current run rate (runs per over) from score and overs bowled.

    Args:
        runs: Total runs scored so far (non-negative integer).
        overs_completed: Complete 6-ball overs bowled (non-negative integer).
        balls_completed: Legal deliveries bowled in the current over (0 to 5).

    Returns:
        Dictionary with run_rate, total_balls, overs_notation, and decimal_overs.
    """
    runs_int = _to_int(runs, "Runs")
    if runs_int < 0:
        raise CricketValidationError("Runs cannot be negative.")
    total_balls = overs_to_balls(overs_completed, balls_completed)
    decimal_overs = round(total_balls / 6.0, 4) if total_balls > 0 else 0.0
    run_rate = round((runs_int / total_balls) * 6.0, 2) if total_balls > 0 else 0.0

    return {
        "tool": "calculate_run_rate",
        "runs": runs_int,
        "overs_notation": balls_to_overs_notation(total_balls),
        "total_balls": total_balls,
        "decimal_overs": decimal_overs,
        "run_rate": run_rate,
        "note": "No deliveries bowled yet; run rate defaults to 0.0." if total_balls == 0 else None,
    }


def calculate_required_run_rate(
    runs_remaining: int, balls_remaining: int
) -> dict[str, Any]:
    """Calculate required run rate (runs per over) needed to reach a target.

    Args:
        runs_remaining: Runs still needed to win (integer; <= 0 means target achieved).
        balls_remaining: Legal deliveries remaining (integer >= 0).

    Returns:
        Dictionary with required_run_rate, runs_per_ball, and feasibility label.
    """
    runs_rem = _to_int(runs_remaining, "Runs remaining")
    balls_rem = _to_int(balls_remaining, "Balls remaining")
    if balls_rem < 0:
        raise CricketValidationError("Balls remaining cannot be negative.")

    if runs_rem <= 0:
        return {
            "tool": "calculate_required_run_rate",
            "runs_remaining": 0,
            "balls_remaining": balls_rem,
            "overs_remaining": balls_to_overs_notation(balls_rem),
            "required_run_rate": 0.0,
            "runs_per_ball": 0.0,
            "status": "target_achieved",
            "difficulty": "Complete",
        }

    if balls_rem == 0:
        return {
            "tool": "calculate_required_run_rate",
            "runs_remaining": runs_rem,
            "balls_remaining": 0,
            "overs_remaining": "0.0",
            "required_run_rate": None,
            "runs_per_ball": None,
            "status": "no_balls_remaining",
            "difficulty": "Impossible",
        }

    rrr = round((runs_rem / balls_rem) * 6.0, 2)
    rpb = round(runs_rem / balls_rem, 2)
    if rrr <= 4.5:
        difficulty = "Comfortable"
    elif rrr <= 7.5:
        difficulty = "Manageable"
    elif rrr <= 10.5:
        difficulty = "Challenging"
    elif rrr <= 14.0:
        difficulty = "High Pressure"
    else:
        difficulty = "Extreme"

    return {
        "tool": "calculate_required_run_rate",
        "runs_remaining": runs_rem,
        "balls_remaining": balls_rem,
        "overs_remaining": balls_to_overs_notation(balls_rem),
        "required_run_rate": rrr,
        "runs_per_ball": rpb,
        "status": "chase_in_progress",
        "difficulty": difficulty,
    }


def calculate_batting_strike_rate(runs: int, balls_faced: int) -> dict[str, Any]:
    """Calculate batting strike rate = (runs / balls_faced) * 100.

    Args:
        runs: Runs scored by the batter (non-negative integer).
        balls_faced: Legal deliveries faced by the batter (non-negative integer).
    """
    runs_int = _to_int(runs, "Runs")
    balls_int = _to_int(balls_faced, "Balls faced")
    if runs_int < 0:
        raise CricketValidationError("Batter runs cannot be negative.")
    if balls_int < 0:
        raise CricketValidationError("Balls faced cannot be negative.")

    if balls_int == 0:
        sr = 0.0
        note = "No balls faced; strike rate defaults to 0.0."
    else:
        sr = round((runs_int / balls_int) * 100.0, 2)
        note = None

    return {
        "tool": "calculate_batting_strike_rate",
        "runs": runs_int,
        "balls_faced": balls_int,
        "strike_rate": sr,
        "note": note,
    }


def calculate_bowling_economy(
    runs_conceded: int, overs_completed: int, balls_completed: int = 0
) -> dict[str, Any]:
    """Calculate bowling economy rate = runs_conceded / decimal_overs.

    Args:
        runs_conceded: Runs conceded by the bowler (non-negative integer).
        overs_completed: Complete overs bowled (non-negative integer).
        balls_completed: Extra legal deliveries in current over (0 to 5).
    """
    runs_int = _to_int(runs_conceded, "Runs conceded")
    if runs_int < 0:
        raise CricketValidationError("Runs conceded cannot be negative.")
    total_balls = overs_to_balls(overs_completed, balls_completed)

    if total_balls == 0:
        econ = 0.0
        note = "No deliveries bowled; economy defaults to 0.0."
    else:
        econ = round((runs_int / total_balls) * 6.0, 2)
        note = None

    return {
        "tool": "calculate_bowling_economy",
        "runs_conceded": runs_int,
        "overs_notation": balls_to_overs_notation(total_balls),
        "total_balls": total_balls,
        "economy_rate": econ,
        "note": note,
    }


def calculate_player_metrics(player: dict[str, Any]) -> dict[str, Any]:
    """Compute complete derived batting and bowling metrics for a player record."""
    name = str(player.get("name") or "Unknown Player").strip()
    team = str(player.get("team") or "Unknown Team").strip()
    role = str(player.get("role") or "All-rounder").strip()
    fmt = normalize_format(player.get("format") or "T20")

    runs = _to_int(player.get("runs", 0), f"{name} runs")
    balls_faced = _to_int(player.get("balls_faced", 0), f"{name} balls faced")
    innings_bat = _to_int(player.get("innings_batted", 1), f"{name} innings batted")
    dismissals = _to_int(player.get("dismissals", innings_bat), f"{name} dismissals")
    fours = _to_int(player.get("fours", 0), f"{name} fours")
    sixes = _to_int(player.get("sixes", 0), f"{name} sixes")

    bowling_overs_raw = player.get("bowling_overs", 0)
    if isinstance(bowling_overs_raw, str) and "." in bowling_overs_raw:
        b_ov, b_bl = parse_overs_notation(bowling_overs_raw)
    elif isinstance(bowling_overs_raw, float):
        b_ov, b_bl = parse_overs_notation(bowling_overs_raw)
    else:
        b_ov = _to_int(bowling_overs_raw, f"{name} bowling overs")
        b_bl = _to_int(player.get("bowling_balls", 0), f"{name} bowling balls")

    runs_conceded = _to_int(player.get("runs_conceded", 0), f"{name} runs conceded")
    wickets = _to_int(player.get("wickets", 0), f"{name} wickets")

    if any(v < 0 for v in [runs, balls_faced, innings_bat, dismissals, fours, sixes, runs_conceded, wickets]):
        raise CricketValidationError(f"Player '{name}' cannot have negative statistics.")

    sr_res = calculate_batting_strike_rate(runs, balls_faced)
    econ_res = calculate_bowling_economy(runs_conceded, b_ov, b_bl)

    boundary_runs = fours * 4 + sixes * 6
    if runs > 0 and boundary_runs > runs:
        # Guard against impossible boundary totals in manual entry
        raise CricketValidationError(
            f"Player '{name}' has boundary runs ({boundary_runs}) exceeding total runs ({runs})."
        )

    batting_avg_input = player.get("batting_average")
    if batting_avg_input not in (None, ""):
        batting_avg = round(_to_float(batting_avg_input, f"{name} batting average"), 2)
    elif dismissals > 0:
        batting_avg = round(runs / dismissals, 2)
    else:
        batting_avg = round(float(runs), 2) if runs > 0 else 0.0

    bowling_avg_input = player.get("bowling_average")
    if bowling_avg_input not in (None, ""):
        bowling_avg = round(_to_float(bowling_avg_input, f"{name} bowling average"), 2)
    elif wickets > 0:
        bowling_avg = round(runs_conceded / wickets, 2)
    else:
        bowling_avg = None

    boundary_pct = round((boundary_runs / runs) * 100.0, 1) if runs > 0 else 0.0
    bowl_balls = econ_res["total_balls"]
    bowling_sr = round(bowl_balls / wickets, 2) if (wickets > 0 and bowl_balls > 0) else None

    return {
        "name": name,
        "team": team,
        "role": role,
        "format": fmt,
        "runs": runs,
        "balls_faced": balls_faced,
        "batting_average": batting_avg,
        "strike_rate": sr_res["strike_rate"],
        "fours": fours,
        "sixes": sixes,
        "boundaries": fours + sixes,
        "boundary_runs": boundary_runs,
        "boundary_pct": boundary_pct,
        "bowling_overs": econ_res["overs_notation"],
        "bowling_balls": bowl_balls,
        "runs_conceded": runs_conceded,
        "wickets": wickets,
        "economy_rate": econ_res["economy_rate"],
        "bowling_average": bowling_avg,
        "bowling_strike_rate": bowling_sr,
        "matches": _to_int(player.get("matches", 0), f"{name} matches"),
        "is_sample": bool(player.get("is_sample", False)),
    }


def _determine_match_phase(fmt: str, overs_completed: int, balls_completed: int, innings_number: int) -> str:
    decimal_overs = overs_completed + balls_completed / 6.0
    if fmt == "T20":
        if decimal_overs <= 6:
            return "Powerplay (Overs 1–6)"
        if decimal_overs <= 15:
            return "Middle Overs (Overs 7–15)"
        return "Death Overs (Overs 16–20)"
    if fmt == "ODI":
        if decimal_overs <= 10:
            return "Powerplay 1 (Overs 1–10)"
        if decimal_overs <= 40:
            return "Middle Overs (Overs 11–40)"
        return "Death Overs (Overs 41–50)"
    # Test cricket
    if innings_number == 1:
        return "1st Innings — Setting Foundation"
    if innings_number == 2:
        return "2nd Innings — Responding to First Total"
    if innings_number == 3:
        return "3rd Innings — Building a Lead"
    return "4th Innings — Final Chase / Survival"


def analyze_match_situation(
    match_format: str,
    batting_team: str,
    bowling_team: str,
    current_score: int,
    wickets_lost: int,
    overs_completed: int,
    balls_completed: int = 0,
    target_score: int | None = None,
    innings_number: int = 1,
    test_days_remaining: float | None = None,
    overs_remaining_override: float | None = None,
) -> dict[str, Any]:
    """Perform a comprehensive, format-aware cricket match situation analysis.

    Correctly handles T20 (20 overs), ODI (50 overs), and Test (4 innings,
    90 overs/day baseline or explicit overs remaining override).

    Args:
        match_format: 'T20', 'ODI', or 'Test'.
        batting_team: Name of the team currently batting.
        bowling_team: Name of the team currently bowling.
        current_score: Current runs on the board.
        wickets_lost: Wickets lost so far (0 to 10).
        overs_completed: Complete overs bowled (non-negative integer).
        balls_completed: Extra balls in the current over (0 to 5).
        target_score: Target score to win (optional; used for T20/ODI 2nd inns or Test 4th inns).
        innings_number: 1-2 for T20/ODI, 1-4 for Test.
        test_days_remaining: Optional remaining days (e.g. 1.0, 0.5) for Test context.
        overs_remaining_override: Optional exact overs left in the day/match for Test cricket.
    """
    fmt = normalize_format(match_format)
    cfg = FORMAT_CONFIG[fmt]

    bat_team = str(batting_team or "Batting Team").strip()
    bowl_team = str(bowling_team or "Bowling Team").strip()
    if not bat_team or not bowl_team:
        raise CricketValidationError("Both batting and bowling team names are required.")

    score = _to_int(current_score, "Current score")
    wickets = _to_int(wickets_lost, "Wickets lost")
    inns = _to_int(innings_number, "Innings number")
    target = _to_int(target_score, "Target score", allow_none=True)

    if score < 0:
        raise CricketValidationError("Current score cannot be negative.")
    if wickets < 0 or wickets > 10:
        raise CricketValidationError("Wickets lost must be between 0 and 10.")
    if inns < 1 or inns > cfg["max_innings"]:
        raise CricketValidationError(
            f"For {cfg['label']} cricket, innings number must be between 1 and {cfg['max_innings']}."
        )
    if target is not None and target <= 0:
        raise CricketValidationError("Target score must be a positive integer.")

    balls_bowled = overs_to_balls(overs_completed, balls_completed)
    if fmt in {"T20", "ODI"} and balls_bowled > cfg["max_balls"]:
        raise CricketValidationError(
            f"{cfg['label']} innings cannot exceed {cfg['max_overs']} overs ({cfg['max_balls']} balls)."
        )
    if fmt == "TEST" and balls_bowled > 2700:
        raise CricketValidationError("Test innings overs exceed maximum plausible 5-day allocation.")

    crr_info = calculate_run_rate(score, overs_completed, balls_completed)
    crr = crr_info["run_rate"]
    wickets_remaining = 10 - wickets

    # Balls remaining logic per format
    if fmt in {"T20", "ODI"}:
        max_balls = cfg["max_balls"]
        balls_remaining = max(0, max_balls - balls_bowled)
        overs_remaining_str = balls_to_overs_notation(balls_remaining)
    else:
        # Test format: explicit override > days_remaining * 90 > standard 90-over day balance
        override_val = _to_float(overs_remaining_override, "Overs remaining", allow_none=True)
        days_val = _to_float(test_days_remaining, "Test days remaining", allow_none=True)
        if override_val is not None:
            if override_val < 0:
                raise CricketValidationError("Overs remaining cannot be negative.")
            ov_r, bl_r = parse_overs_notation(override_val)
            balls_remaining = ov_r * 6 + bl_r
        elif days_val is not None:
            if days_val < 0 or days_val > 5:
                raise CricketValidationError("Test days remaining must be between 0 and 5.")
            balls_remaining = int(round(days_val * 90 * 6))
        elif target is not None and inns == 4:
            balls_remaining = 540  # Default final day = 90 overs reference
        else:
            balls_remaining = None
        overs_remaining_str = (
            balls_to_overs_notation(balls_remaining) if balls_remaining is not None else "Open (Test)"
        )

    is_chase = target is not None and (
        (fmt in {"T20", "ODI"} and inns == 2) or (fmt == "TEST" and inns == 4) or target is not None
    )

    runs_remaining = None
    required_run_rate = None
    rrr_info = None
    pressure_gap = None
    projected_final_score = None
    match_status = "In Progress"

    if target is not None:
        runs_remaining = max(0, target - score)
        if wickets == 10 and score < target:
            match_status = f"All Out — {bowl_team} won by {target - 1 - score} runs"
            required_run_rate = None
        elif score >= target:
            match_status = f"Target Achieved — {bat_team} won by {wickets_remaining} wicket(s)"
            required_run_rate = 0.0
            rrr_info = calculate_required_run_rate(0, balls_remaining or 0)
        elif balls_remaining == 0:
            if score == target - 1:
                match_status = "Match Tied"
            else:
                match_status = f"Innings Complete — {bowl_team} won by {target - 1 - score} runs"
            required_run_rate = None
            rrr_info = calculate_required_run_rate(runs_remaining, 0)
        elif balls_remaining is not None:
            rrr_info = calculate_required_run_rate(runs_remaining, balls_remaining)
            required_run_rate = rrr_info["required_run_rate"]
            pressure_gap = round(required_run_rate - crr, 2)
            projected_final_score = int(round(score + (crr * balls_remaining / 6.0)))
    else:
        if wickets == 10:
            match_status = f"Innings Complete — {bat_team} all out for {score}"
            projected_final_score = score
        elif fmt in {"T20", "ODI"}:
            if balls_remaining == 0:
                match_status = f"Innings Complete — {bat_team} finished on {score}/{wickets}"
                projected_final_score = score
            else:
                # Project using current run rate for remaining overs
                base_rate = crr if balls_bowled > 0 else cfg["par_run_rate"]
                projected_final_score = int(round(score + base_rate * (balls_remaining / 6.0)))
        else:
            # Test match non-chase innings: project 90-over / next 30-over session additions
            base_rate = crr if balls_bowled > 0 else cfg["par_run_rate"]
            projected_final_score = int(round(score + base_rate * 30.0))

    phase = _determine_match_phase(fmt, overs_completed, balls_completed, inns)
    par_rr = cfg["par_run_rate"]

    # Deterministic baseline advantage & tactical signals (grounded purely in computed metrics)
    if target is not None and rrr_info is not None:
        if match_status.startswith("Target Achieved"):
            advantage_team = bat_team
            momentum_index = 100
            pressure_level = "Resolved"
        elif wickets == 10 or (balls_remaining == 0 and score < target):
            advantage_team = bowl_team
            momentum_index = 0
            pressure_level = "Resolved"
        else:
            # Compare RRR vs CRR and wickets remaining
            gap = (required_run_rate or 0) - crr
            wicket_factor = (wickets_remaining - 5) * 6.5
            raw_index = 50 - (gap * (8.0 if fmt == "T20" else 11.0 if fmt == "ODI" else 14.0)) + wicket_factor
            momentum_index = int(max(5, min(95, round(raw_index))))
            if momentum_index >= 58:
                advantage_team = bat_team
            elif momentum_index <= 42:
                advantage_team = bowl_team
            else:
                advantage_team = "Evenly Poised"

            if (required_run_rate or 0) > par_rr * 1.45 or wickets_remaining <= 3:
                pressure_level = "High"
            elif (required_run_rate or 0) > par_rr * 1.1 or wickets_remaining <= 5:
                pressure_level = "Moderate"
            else:
                pressure_level = "Low"
    else:
        rr_diff = crr - par_rr
        wicket_factor = (wickets_remaining - (7 if balls_bowled < 60 else 5)) * 5.0
        raw_index = 50 + rr_diff * (6.0 if fmt == "T20" else 9.0 if fmt == "ODI" else 11.0) + wicket_factor
        momentum_index = int(max(10, min(90, round(raw_index))))
        if momentum_index >= 58:
            advantage_team = bat_team
        elif momentum_index <= 42:
            advantage_team = bowl_team
        else:
            advantage_team = "Evenly Poised"
        pressure_level = "High" if wickets_remaining <= 4 else "Moderate" if wickets_remaining <= 6 else "Low"

    # Build format-aware tactical notes grounded in real calculated numbers
    strategic_signals: list[str] = []
    if is_chase and target is not None and required_run_rate is not None and balls_remaining and balls_remaining > 0:
        strategic_signals.append(
            f"{bat_team} need {runs_remaining} runs from {balls_remaining} balls ({overs_remaining_str} overs) at RRR {required_run_rate:.2f} vs CRR {crr:.2f}."
        )
        if pressure_gap is not None and pressure_gap > 1.5:
            strategic_signals.append(
                f"Scoring pace is {pressure_gap:.2f} RPO behind the required rate — controlled acceleration or matchup targeting is needed."
            )
        elif pressure_gap is not None and pressure_gap < -1.0:
            strategic_signals.append(
                f"Scoring pace is {abs(pressure_gap):.2f} RPO ahead of the required rate — risk-managed strike rotation protects the chase."
            )
        if wickets_remaining <= 3:
            strategic_signals.append(
                f"Only {wickets_remaining} wicket(s) in hand: avoid high-risk aerial shots early in an over; target 1-2 bad balls per over."
            )
        elif wickets_remaining >= 7 and fmt in {"T20", "ODI"}:
            strategic_signals.append(
                f"{wickets_remaining} wickets remaining provides batting depth to launch a structured attack against weaker bowling matchups."
            )
        if fmt == "TEST":
            strategic_signals.append(
                f"Test 4th-innings chase estimate assumes {overs_remaining_str} overs remaining; weather, bad light, and pitch wear can reduce effective overs."
            )
    else:
        strategic_signals.append(
            f"{bat_team} are scoring at {crr:.2f} RPO (format par reference: {par_rr:.2f} RPO) with {wickets_remaining} wickets in hand."
        )
        if fmt == "TEST":
            strategic_signals.append(
                f"In Test innings {inns}, prioritize session control and wicket preservation (projected +~{int(round((crr or par_rr)*30))} runs over the next 30-over session at current tempo)."
            )
        elif projected_final_score is not None:
            strategic_signals.append(
                f"At the current rate of {crr:.2f} RPO, {bat_team} project to finish around {projected_final_score} (estimate based on linear run-rate continuation)."
            )

    return {
        "tool": "analyze_match_situation",
        "match_format": cfg["label"],
        "format_code": fmt,
        "batting_team": bat_team,
        "bowling_team": bowl_team,
        "innings_number": inns,
        "current_score": score,
        "wickets_lost": wickets,
        "wickets_remaining": wickets_remaining,
        "overs_completed": overs_completed,
        "balls_completed": balls_completed,
        "overs_notation": crr_info["overs_notation"],
        "balls_bowled": balls_bowled,
        "target_score": target,
        "runs_remaining": runs_remaining,
        "balls_remaining": balls_remaining,
        "overs_remaining": overs_remaining_str,
        "current_run_rate": crr,
        "required_run_rate": required_run_rate,
        "pressure_gap": pressure_gap,
        "format_par_run_rate": par_rr,
        "projected_final_score": projected_final_score,
        "match_phase": phase,
        "match_status": match_status,
        "pressure_level": pressure_level,
        "difficulty": rrr_info["difficulty"] if rrr_info else "N/A",
        "advantage_team": advantage_team,
        "momentum_index": momentum_index,
        "strategic_signals": strategic_signals,
        "is_estimate": True,
    }


def compare_players(players: list[dict[str, Any]], metric_focus: str = "overall") -> dict[str, Any]:
    """Compare two or more players strictly using their supplied cricket statistics.

    Args:
        players: List of player stat dictionaries (at least 2 players).
        metric_focus: 'overall', 'batting', or 'bowling'.
    """
    if not isinstance(players, list) or len(players) < 2:
        raise CricketValidationError("Provide at least 2 players to compare.")

    focus = str(metric_focus or "overall").strip().lower()
    if focus not in {"overall", "batting", "bowling"}:
        focus = "overall"

    processed = [calculate_player_metrics(p) for p in players]

    # Build objective rankings based on actual supplied figures
    batting_leader = max(
        processed, key=lambda p: (p["runs"], p["strike_rate"], p["batting_average"])
    )
    sr_leader = max(processed, key=lambda p: p["strike_rate"])
    avg_leader = max(processed, key=lambda p: p["batting_average"])
    boundary_leader = max(processed, key=lambda p: p["boundaries"])

    bowlers = [p for p in processed if p["bowling_balls"] > 0 or p["wickets"] > 0]
    if bowlers:
        wicket_leader = max(
            bowlers, key=lambda p: (p["wickets"], -(p["economy_rate"] if p["economy_rate"] else 99))
        )
        economy_leader = min(
            [b for b in bowlers if b["bowling_balls"] > 0] or bowlers,
            key=lambda p: p["economy_rate"],
        )
    else:
        wicket_leader = None
        economy_leader = None

    # Normalized comparative index (0–100 scale, strictly derived from compared group)
    max_runs = max((p["runs"] for p in processed), default=1) or 1
    max_sr = max((p["strike_rate"] for p in processed), default=1) or 1
    max_avg = max((p["batting_average"] for p in processed), default=1) or 1
    max_wkts = max((p["wickets"] for p in processed), default=1) or 1
    min_econ = min((p["economy_rate"] for p in bowlers if p["economy_rate"] > 0), default=0)

    scored_players = []
    for p in processed:
        bat_score = (
            (p["runs"] / max_runs) * 40
            + (p["batting_average"] / max_avg) * 30
            + (p["strike_rate"] / max_sr) * 30
        )
        if bowlers and p["bowling_balls"] > 0:
            econ_component = (min_econ / p["economy_rate"]) * 45 if p["economy_rate"] > 0 else 45
            bowl_score = (p["wickets"] / max_wkts) * 55 + econ_component
        else:
            bowl_score = 0.0

        if focus == "batting":
            composite = bat_score
        elif focus == "bowling":
            composite = bowl_score
        else:
            composite = bat_score * 0.65 + bowl_score * 0.35 if bowlers else bat_score

        entry = dict(p)
        entry["batting_index"] = round(bat_score, 1)
        entry["bowling_index"] = round(bowl_score, 1)
        entry["comparison_index"] = round(composite, 1)
        scored_players.append(entry)

    scored_players.sort(key=lambda x: x["comparison_index"], reverse=True)
    winner = scored_players[0]

    insights: list[str] = [
        f"Based on supplied {focus} metrics, {winner['name']} leads with a comparative index of {winner['comparison_index']}/100.",
        f"Highest run-scorer: {batting_leader['name']} ({batting_leader['runs']} runs); best strike rate: {sr_leader['name']} ({sr_leader['strike_rate']:.2f}); best average: {avg_leader['name']} ({avg_leader['batting_average']:.2f}).",
    ]
    if wicket_leader and economy_leader:
        insights.append(
            f"Top wicket-taker: {wicket_leader['name']} ({wicket_leader['wickets']} wkts); most economical: {economy_leader['name']} ({economy_leader['economy_rate']:.2f} econ)."
        )

    return {
        "tool": "compare_players",
        "metric_focus": focus,
        "players": scored_players,
        "leaders": {
            "overall_leader": winner["name"],
            "runs_leader": batting_leader["name"],
            "strike_rate_leader": sr_leader["name"],
            "batting_average_leader": avg_leader["name"],
            "boundary_leader": boundary_leader["name"],
            "wicket_leader": wicket_leader["name"] if wicket_leader else None,
            "economy_leader": economy_leader["name"] if economy_leader else None,
        },
        "insights": insights,
        "note": "Comparative index is normalized strictly across the selected players and is not an official ICC rating.",
    }


def simulate_match_scenarios(
    runs_required: int,
    balls_remaining: int,
    wickets_remaining: int,
    projected_scoring_rate: float,
    match_format: str = "T20",
) -> dict[str, Any]:
    """Simulate multiple scoring-rate scenarios to compare chase outcomes.

    All outputs are explicitly marked as mathematical estimates, NOT guaranteed predictions.

    Args:
        runs_required: Runs still required to reach the target (> 0).
        balls_remaining: Legal deliveries remaining (> 0).
        wickets_remaining: Wickets in hand (1 to 10).
        projected_scoring_rate: User's baseline projected run rate (runs per over).
        match_format: 'T20', 'ODI', or 'Test'.
    """
    fmt = normalize_format(match_format)
    runs_req = _to_int(runs_required, "Runs required")
    balls_rem = _to_int(balls_remaining, "Balls remaining")
    wkts_rem = _to_int(wickets_remaining, "Wickets remaining")
    base_rr = _to_float(projected_scoring_rate, "Projected scoring rate")

    if runs_req <= 0:
        raise CricketValidationError("Runs required must be greater than 0 for simulation.")
    if balls_rem <= 0:
        raise CricketValidationError("Balls remaining must be greater than 0 for simulation.")
    max_balls = {"T20": 120, "ODI": 300, "TEST": 2700}[fmt]
    if balls_rem > max_balls:
        max_overs = max_balls // 6
        limit_note = " across a five-day match" if fmt == "TEST" else " per innings"
        raise CricketValidationError(
            f"{FORMAT_CONFIG[fmt]['label']} simulation cannot exceed {max_balls} balls "
            f"({max_overs} overs){limit_note}."
        )
    if wkts_rem < 1 or wkts_rem > 10:
        raise CricketValidationError("Wickets remaining must be between 1 and 10.")
    if base_rr < 0 or base_rr > 36:
        raise CricketValidationError("Projected scoring rate must be between 0 and 36 RPO.")

    rrr = round((runs_req / balls_rem) * 6.0, 2)
    overs_rem = balls_rem / 6.0

    # Format-sensitive rate step deltas
    delta = 1.5 if fmt == "T20" else 1.0 if fmt == "ODI" else 0.7
    candidate_rates = [
        ("Conservative", max(1.0, round(base_rr - delta, 2)), "Low risk — preserves wickets"),
        ("Baseline Projected", round(base_rr, 2), "Matches your projected tempo"),
        ("Accelerated", round(base_rr + delta, 2), "Moderate-high risk — targets key overs"),
        ("All-Out Attack", round(base_rr + delta * 2, 2), "High wicket risk — boundary focus"),
    ]
    if abs(rrr - base_rr) >= 0.35:
        candidate_rates.append(
            ("Required-Rate Parity", rrr, "Exact pace needed to finish on the final ball")
        )

    # Sort cleanly by scoring rate
    candidate_rates.sort(key=lambda item: item[1])

    scenarios = []
    for label, rate, posture in candidate_rates:
        projected_runs = round(rate * overs_rem, 1)
        margin = round(projected_runs - runs_req, 1)
        # Estimate balls needed if target reached
        if rate > 0:
            balls_needed = math.ceil((runs_req / rate) * 6.0)
        else:
            balls_needed = None

        # Wicket survival factor — purely heuristic risk estimate scaled by format & rate excess
        par_rr = FORMAT_CONFIG[fmt]["par_run_rate"]
        aggression = max(0.0, rate - par_rr)
        wicket_risk_factor = round(min(9.5, (aggression * 0.28 + 0.55) * (overs_rem / (4.0 if fmt == "T20" else 10.0 if fmt == "ODI" else 20.0))), 1)
        wicket_risk_factor = min(wkts_rem, max(0.5, wicket_risk_factor))
        est_wickets_lost = int(round(wicket_risk_factor))

        if projected_runs >= runs_req and est_wickets_lost < wkts_rem:
            outcome = f"Target Reached (+{margin:.0f} run buffer)"
            verdict = "Favorable"
        elif projected_runs >= runs_req:
            outcome = f"Close Finish (high wicket risk: ~{est_wickets_lost} wkts)"
            verdict = "High Risk"
        else:
            outcome = f"Short by {abs(margin):.0f} runs"
            verdict = "Unfavorable"

        # Progression curve (5 checkpoints for Chart.js)
        checkpoints = []
        steps = min(6, max(2, balls_rem if balls_rem < 6 else 6))
        for i in range(steps + 1):
            frac = i / steps
            b_elapsed = int(round(balls_rem * frac))
            checkpoints.append({
                "overs": balls_to_overs_notation(b_elapsed),
                "runs_scored": round(rate * (b_elapsed / 6.0), 1),
                "target_pace": round(rrr * (b_elapsed / 6.0), 1),
            })

        scenarios.append({
            "scenario_name": label,
            "run_rate": rate,
            "tactical_posture": posture,
            "projected_runs": projected_runs,
            "runs_margin": margin,
            "estimated_balls_needed": balls_needed,
            "estimated_overs_needed": balls_to_overs_notation(balls_needed) if balls_needed else "N/A",
            "balls_to_spare": (balls_rem - balls_needed) if (balls_needed is not None and balls_needed <= balls_rem) else 0,
            "estimated_wickets_lost": est_wickets_lost,
            "risk_estimate_type": "heuristic_only",
            "outcome": outcome,
            "verdict": verdict,
            "progression": checkpoints,
        })

    return {
        "tool": "simulate_match_scenarios",
        "disclaimer": "SIMULATION ESTIMATE ONLY — mathematically modeled scenarios, not guaranteed match predictions.",
        "match_format": FORMAT_CONFIG[fmt]["label"],
        "inputs": {
            "runs_required": runs_req,
            "balls_remaining": balls_rem,
            "overs_remaining": balls_to_overs_notation(balls_rem),
            "wickets_remaining": wkts_rem,
            "projected_scoring_rate": round(base_rr, 2),
            "required_run_rate": rrr,
        },
        "scenarios": scenarios,
    }


def compare_teams(
    team_a_name: str,
    team_a_players: list[dict[str, Any]],
    team_b_name: str,
    team_b_players: list[dict[str, Any]],
    match_format: str = "T20",
) -> dict[str, Any]:
    """Compare teams using supplied player records; unavailable bowling data stays N/A."""
    fmt = normalize_format(match_format)
    if not team_a_players or not team_b_players:
        raise CricketValidationError("Both teams must have at least one player with stats to compare.")

    def summarize_team(name: str, raw_players: list[dict[str, Any]]) -> dict[str, Any]:
        metrics = [calculate_player_metrics(p) for p in raw_players]
        total_runs = sum(p["runs"] for p in metrics)
        total_balls = sum(p["balls_faced"] for p in metrics)
        total_fours = sum(p["fours"] for p in metrics)
        total_sixes = sum(p["sixes"] for p in metrics)
        total_wickets = sum(p["wickets"] for p in metrics)
        total_bowl_balls = sum(p["bowling_balls"] for p in metrics)
        total_runs_conceded = sum(p["runs_conceded"] for p in metrics)

        team_sr = round((total_runs / total_balls) * 100.0, 2) if total_balls > 0 else None
        team_bat_avg = round(sum(p["batting_average"] for p in metrics) / len(metrics), 2)
        has_bowling_data = total_bowl_balls > 0
        team_econ = round((total_runs_conceded / total_bowl_balls) * 6.0, 2) if has_bowling_data else None
        team_bowl_avg = round(total_runs_conceded / total_wickets, 2) if total_wickets > 0 else None
        top_batter = max(metrics, key=lambda p: p["runs"])
        bowlers_with_data = [p for p in metrics if p["bowling_balls"] > 0]
        top_bowler = (
            max(bowlers_with_data, key=lambda p: (p["wickets"], -(p["economy_rate"] or float("inf"))))
            if bowlers_with_data else None
        )

        return {
            "team_name": name,
            "player_count": len(metrics),
            "total_runs": total_runs,
            "total_balls_faced": total_balls,
            "team_strike_rate": team_sr,
            "avg_batting_average": team_bat_avg,
            "total_fours": total_fours,
            "total_sixes": total_sixes,
            "total_boundaries": total_fours + total_sixes,
            "total_wickets": total_wickets,
            "total_runs_conceded": total_runs_conceded if has_bowling_data else None,
            "team_overs_bowled": balls_to_overs_notation(total_bowl_balls) if has_bowling_data else None,
            "team_economy": team_econ,
            "team_bowling_average": team_bowl_avg,
            "has_bowling_data": has_bowling_data,
            "top_batter": {"name": top_batter["name"], "runs": top_batter["runs"], "sr": top_batter["strike_rate"]},
            "top_bowler": (
                {"name": top_bowler["name"], "wickets": top_bowler["wickets"], "economy": top_bowler["economy_rate"]}
                if top_bowler else None
            ),
            "players": metrics,
        }

    sum_a = summarize_team(team_a_name.strip() or "Team A", team_a_players)
    sum_b = summarize_team(team_b_name.strip() or "Team B", team_b_players)

    categories = [
        ("Total Runs", sum_a["total_runs"], sum_b["total_runs"], True),
        ("Team Strike Rate", sum_a["team_strike_rate"], sum_b["team_strike_rate"], True),
        ("Average Player Batting Average", sum_a["avg_batting_average"], sum_b["avg_batting_average"], True),
        ("Boundaries", sum_a["total_boundaries"], sum_b["total_boundaries"], True),
        ("Total Wickets", sum_a["total_wickets"], sum_b["total_wickets"], True),
        ("Bowling Economy (lower better)", sum_a["team_economy"], sum_b["team_economy"], False),
    ]

    wins_a = wins_b = 0
    breakdown = []
    for label, va, vb, higher_better in categories:
        if va is None or vb is None:
            edge = "N/A"
        elif va == vb:
            edge = "Even"
        elif (va > vb and higher_better) or (va < vb and not higher_better):
            edge = sum_a["team_name"]
            wins_a += 1
        else:
            edge = sum_b["team_name"]
            wins_b += 1
        breakdown.append({"metric": label, "team_a": va, "team_b": vb, "edge": edge})

    if wins_a > wins_b:
        overall_edge = sum_a["team_name"]
    elif wins_b > wins_a:
        overall_edge = sum_b["team_name"]
    else:
        overall_edge = "Evenly Matched"

    return {
        "tool": "compare_teams",
        "match_format": FORMAT_CONFIG[fmt]["label"],
        "team_a": sum_a,
        "team_b": sum_b,
        "category_breakdown": breakdown,
        "overall_edge": overall_edge,
        "score_split": {sum_a["team_name"]: wins_a, sum_b["team_name"]: wins_b},
        "note": "Team comparison aggregates supplied player records only; missing statistics are shown as N/A and are not treated as zero.",
    }
