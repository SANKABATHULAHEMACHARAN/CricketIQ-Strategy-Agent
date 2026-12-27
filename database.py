"""SQLite persistence layer for CricketIQ.

Stores match analysis history, player statistics, saved comparisons,
scenario simulations, and Ask CricketIQ chat history.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from cricket_tools import calculate_player_metrics
from sample_data import SAMPLE_PLAYERS

DEFAULT_DB_PATH = os.environ.get("CRICKETIQ_DB_PATH", "data/cricketiq.db")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class Database:
    """Thread-friendly SQLite wrapper using per-operation connections."""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or os.environ.get("CRICKETIQ_DB_PATH", DEFAULT_DB_PATH)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create schema if absent and seed clearly labeled sample players once."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS players (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    team TEXT NOT NULL,
                    role TEXT NOT NULL,
                    format TEXT NOT NULL,
                    matches INTEGER NOT NULL DEFAULT 0,
                    innings_batted INTEGER NOT NULL DEFAULT 0,
                    dismissals INTEGER NOT NULL DEFAULT 0,
                    runs INTEGER NOT NULL DEFAULT 0,
                    balls_faced INTEGER NOT NULL DEFAULT 0,
                    fours INTEGER NOT NULL DEFAULT 0,
                    sixes INTEGER NOT NULL DEFAULT 0,
                    bowling_overs INTEGER NOT NULL DEFAULT 0,
                    bowling_balls INTEGER NOT NULL DEFAULT 0,
                    runs_conceded INTEGER NOT NULL DEFAULT 0,
                    wickets INTEGER NOT NULL DEFAULT 0,
                    is_sample INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS match_analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_format TEXT NOT NULL,
                    batting_team TEXT NOT NULL,
                    bowling_team TEXT NOT NULL,
                    current_score INTEGER NOT NULL,
                    wickets_lost INTEGER NOT NULL,
                    overs_completed INTEGER NOT NULL,
                    balls_completed INTEGER NOT NULL,
                    target_score INTEGER,
                    innings_number INTEGER NOT NULL DEFAULT 1,
                    current_run_rate REAL NOT NULL,
                    required_run_rate REAL,
                    runs_remaining INTEGER,
                    balls_remaining INTEGER,
                    wickets_remaining INTEGER NOT NULL,
                    analysis_json TEXT NOT NULL,
                    ai_response TEXT NOT NULL,
                    agent_mode TEXT NOT NULL,
                    tool_trace_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS saved_comparisons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    comparison_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    match_format TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scenario_simulations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    match_format TEXT NOT NULL,
                    runs_required INTEGER NOT NULL,
                    balls_remaining INTEGER NOT NULL,
                    wickets_remaining INTEGER NOT NULL,
                    projected_scoring_rate REAL NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    agent_mode TEXT,
                    tool_trace_json TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

            count = conn.execute("SELECT COUNT(*) FROM players").fetchone()[0]
            if count == 0:
                now = _utc_now()
                for p in SAMPLE_PLAYERS:
                    conn.execute(
                        """
                        INSERT INTO players (
                            name, team, role, format, matches, innings_batted, dismissals,
                            runs, balls_faced, fours, sixes, bowling_overs, bowling_balls,
                            runs_conceded, wickets, is_sample, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            p["name"],
                            p["team"],
                            p["role"],
                            p["format"].upper(),
                            p["matches"],
                            p["innings_batted"],
                            p["dismissals"],
                            p["runs"],
                            p["balls_faced"],
                            p["fours"],
                            p["sixes"],
                            p["bowling_overs"],
                            p["bowling_balls"],
                            p["runs_conceded"],
                            p["wickets"],
                            1 if p.get("is_sample", True) else 0,
                            now,
                        ),
                    )

    # ── Players ────────────────────────────────────────────────────────────
    def _row_to_player(self, row: sqlite3.Row) -> dict[str, Any]:
        raw = dict(row)
        metrics = calculate_player_metrics(
            {
                "name": raw["name"],
                "team": raw["team"],
                "role": raw["role"],
                "format": raw["format"],
                "matches": raw["matches"],
                "innings_batted": raw["innings_batted"],
                "dismissals": raw["dismissals"],
                "runs": raw["runs"],
                "balls_faced": raw["balls_faced"],
                "fours": raw["fours"],
                "sixes": raw["sixes"],
                "bowling_overs": raw["bowling_overs"],
                "bowling_balls": raw["bowling_balls"],
                "runs_conceded": raw["runs_conceded"],
                "wickets": raw["wickets"],
                "is_sample": bool(raw["is_sample"]),
            }
        )
        metrics["id"] = raw["id"]
        metrics["innings_batted"] = raw["innings_batted"]
        metrics["dismissals"] = raw["dismissals"]
        metrics["bowling_overs_int"] = raw["bowling_overs"]
        metrics["bowling_balls_int"] = raw["bowling_balls"]
        metrics["created_at"] = raw["created_at"]
        return metrics

    def list_players(
        self, match_format: str | None = None, team: str | None = None
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM players WHERE 1=1"
        params: list[Any] = []
        if match_format:
            query += " AND UPPER(format) = ?"
            params.append(match_format.strip().upper())
        if team:
            query += " AND LOWER(team) = ?"
            params.append(team.strip().lower())
        query += " ORDER BY is_sample ASC, format ASC, team ASC, runs DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_player(r) for r in rows]

    def get_player(self, player_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM players WHERE id = ?", (player_id,)).fetchone()
        return self._row_to_player(row) if row else None

    def get_players_by_ids(self, player_ids: list[int]) -> list[dict[str, Any]]:
        if not player_ids:
            return []
        placeholders = ",".join("?" for _ in player_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM players WHERE id IN ({placeholders})",
                player_ids,
            ).fetchall()
        return [self._row_to_player(r) for r in rows]

    def add_player(self, data: dict[str, Any]) -> dict[str, Any]:
        # Validate via cricket_tools first
        validated = calculate_player_metrics(data)
        bowl_total = validated["bowling_balls"]
        b_ov = bowl_total // 6
        b_bl = bowl_total % 6
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO players (
                    name, team, role, format, matches, innings_batted, dismissals,
                    runs, balls_faced, fours, sixes, bowling_overs, bowling_balls,
                    runs_conceded, wickets, is_sample, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    validated["name"],
                    validated["team"],
                    validated["role"],
                    validated["format"],
                    int(data.get("matches", 1) or 1),
                    int(data.get("innings_batted", 1) or 1),
                    int(data.get("dismissals", 1) if data.get("dismissals") not in (None, "") else 1),
                    validated["runs"],
                    validated["balls_faced"],
                    validated["fours"],
                    validated["sixes"],
                    b_ov,
                    b_bl,
                    validated["runs_conceded"],
                    validated["wickets"],
                    now,
                ),
            )
            new_id = cur.lastrowid
        return self.get_player(int(new_id))  # type: ignore[return-value]

    def delete_player(self, player_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM players WHERE id = ?", (player_id,))
        return cur.rowcount > 0

    def list_teams(self, match_format: str | None = None) -> list[str]:
        query = "SELECT DISTINCT team FROM players"
        params: list[Any] = []
        if match_format:
            query += " WHERE UPPER(format) = ?"
            params.append(match_format.strip().upper())
        query += " ORDER BY team ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [r[0] for r in rows]

    # ── Match Analyses ─────────────────────────────────────────────────────
    def save_match_analysis(
        self,
        analysis: dict[str, Any],
        ai_response: str,
        agent_mode: str,
        tool_trace: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO match_analyses (
                    match_format, batting_team, bowling_team, current_score, wickets_lost,
                    overs_completed, balls_completed, target_score, innings_number,
                    current_run_rate, required_run_rate, runs_remaining, balls_remaining,
                    wickets_remaining, analysis_json, ai_response, agent_mode,
                    tool_trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis["match_format"],
                    analysis["batting_team"],
                    analysis["bowling_team"],
                    analysis["current_score"],
                    analysis["wickets_lost"],
                    analysis["overs_completed"],
                    analysis["balls_completed"],
                    analysis.get("target_score"),
                    analysis["innings_number"],
                    analysis["current_run_rate"],
                    analysis.get("required_run_rate"),
                    analysis.get("runs_remaining"),
                    analysis.get("balls_remaining"),
                    analysis["wickets_remaining"],
                    json.dumps(analysis),
                    ai_response,
                    agent_mode,
                    json.dumps(tool_trace),
                    now,
                ),
            )
            record_id = cur.lastrowid
        return self.get_match_analysis(int(record_id))  # type: ignore[return-value]

    def get_match_analysis(self, record_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM match_analyses WHERE id = ?", (record_id,)
            ).fetchone()
        if not row:
            return None
        return self._decode_match_analysis(row)

    def _decode_match_analysis(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["analysis"] = json.loads(d.pop("analysis_json"))
        d["tool_trace"] = json.loads(d.pop("tool_trace_json"))
        return d

    def list_match_analyses(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM match_analyses ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._decode_match_analysis(r) for r in rows]

    def delete_match_analysis(self, record_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM match_analyses WHERE id = ?", (record_id,))
        return cur.rowcount > 0

    # ── Saved Comparisons ──────────────────────────────────────────────────
    def save_comparison(
        self,
        comparison_type: str,
        title: str,
        match_format: str,
        payload: dict[str, Any],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO saved_comparisons (
                    comparison_type, title, match_format, payload_json, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (comparison_type, title, match_format, json.dumps(payload), json.dumps(result), now),
            )
            rec_id = cur.lastrowid
        return {
            "id": rec_id,
            "comparison_type": comparison_type,
            "title": title,
            "match_format": match_format,
            "payload": payload,
            "result": result,
            "created_at": now,
        }

    def list_comparisons(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM saved_comparisons ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            d["result"] = json.loads(d.pop("result_json"))
            out.append(d)
        return out

    # ── Scenario Simulations ───────────────────────────────────────────────
    def save_simulation(
        self,
        label: str,
        match_format: str,
        runs_required: int,
        balls_remaining: int,
        wickets_remaining: int,
        projected_scoring_rate: float,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scenario_simulations (
                    label, match_format, runs_required, balls_remaining,
                    wickets_remaining, projected_scoring_rate, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    label,
                    match_format,
                    runs_required,
                    balls_remaining,
                    wickets_remaining,
                    projected_scoring_rate,
                    json.dumps(result),
                    now,
                ),
            )
            rec_id = cur.lastrowid
        return {
            "id": rec_id,
            "label": label,
            "match_format": match_format,
            "runs_required": runs_required,
            "balls_remaining": balls_remaining,
            "wickets_remaining": wickets_remaining,
            "projected_scoring_rate": projected_scoring_rate,
            "result": result,
            "created_at": now,
        }

    def list_simulations(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scenario_simulations ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["result"] = json.loads(d.pop("result_json"))
            out.append(d)
        return out

    # ── Chat History ───────────────────────────────────────────────────────
    def save_chat_message(
        self,
        role: str,
        content: str,
        session_id: str = "default",
        agent_mode: str | None = None,
        tool_trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        trace_str = json.dumps(tool_trace or [])
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    session_id, role, content, agent_mode, tool_trace_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, agent_mode, trace_str, now),
            )
            msg_id = cur.lastrowid
        return {
            "id": msg_id,
            "session_id": session_id,
            "role": role,
            "content": content,
            "agent_mode": agent_mode,
            "tool_trace": tool_trace or [],
            "created_at": now,
        }

    def list_chat_messages(self, session_id: str = "default", limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        out = []
        for r in reversed(rows):
            d = dict(r)
            d["tool_trace"] = json.loads(d.pop("tool_trace_json") or "[]")
            out.append(d)
        return out

    def clear_chat_messages(self, session_id: str = "default") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM chat_messages WHERE session_id = ?", (session_id,)
            )
        return cur.rowcount

    # ── Dashboard Summary Stats ────────────────────────────────────────────
    def get_dashboard_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            return {
                "analyses_count": conn.execute("SELECT COUNT(*) FROM match_analyses").fetchone()[0],
                "players_count": conn.execute("SELECT COUNT(*) FROM players").fetchone()[0],
                "comparisons_count": conn.execute("SELECT COUNT(*) FROM saved_comparisons").fetchone()[0],
                "simulations_count": conn.execute("SELECT COUNT(*) FROM scenario_simulations").fetchone()[0],
                "chats_count": conn.execute("SELECT COUNT(*) FROM chat_messages WHERE role = 'user'").fetchone()[0],
            }
