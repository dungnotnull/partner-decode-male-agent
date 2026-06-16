"""
SQLite memory manager for partner-decode-male-agent.
Tables: analysis_sessions, llm_cost_log, knowledge_hashes.
Thread-safe via threading.Lock.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

DB_PATH = Path(__file__).parent.parent.parent / "data" / "male_partner_memory.db"

CREATE_SESSIONS = """
CREATE TABLE IF NOT EXISTS analysis_sessions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT    NOT NULL,
    session_id       TEXT    NOT NULL UNIQUE,
    audio_path       TEXT,
    duration_seconds REAL,
    behavior_label   TEXT,
    confidence       REAL,
    secondary_label  TEXT,
    gottman_risk     REAL,
    attachment_style TEXT,
    mrni_score       REAL,
    rlt_distress     REAL,
    incongruence_score REAL,
    incongruence_phrase TEXT,
    flat_affect_score REAL,
    brevity_index    REAL,
    pause_ratio      REAL,
    urgency_level    TEXT,
    counseling_recommended INTEGER,
    safety_triggered INTEGER,
    cost_usd         REAL,
    model_used       TEXT
)
"""

CREATE_COST_LOG = """
CREATE TABLE IF NOT EXISTS llm_cost_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_at  TEXT NOT NULL,
    provider   TEXT NOT NULL,
    model      TEXT NOT NULL,
    task       TEXT,
    input_tok  INTEGER,
    output_tok INTEGER,
    cost_usd   REAL
)
"""

CREATE_KNOWLEDGE_HASHES = """
CREATE TABLE IF NOT EXISTS knowledge_hashes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256     TEXT NOT NULL UNIQUE,
    title      TEXT,
    added_at   TEXT NOT NULL
)
"""


class MemoryManager:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(CREATE_SESSIONS)
            conn.execute(CREATE_COST_LOG)
            conn.execute(CREATE_KNOWLEDGE_HASHES)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=30)

    def save_session(self, session_data: dict) -> int:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """INSERT OR REPLACE INTO analysis_sessions
                    (created_at, session_id, audio_path, duration_seconds,
                     behavior_label, confidence, secondary_label,
                     gottman_risk, attachment_style, mrni_score, rlt_distress,
                     incongruence_score, incongruence_phrase,
                     flat_affect_score, brevity_index, pause_ratio,
                     urgency_level, counseling_recommended, safety_triggered,
                     cost_usd, model_used)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        session_data.get("created_at", datetime.utcnow().isoformat()),
                        session_data.get("session_id", ""),
                        session_data.get("audio_path"),
                        session_data.get("duration_seconds"),
                        session_data.get("behavior_label"),
                        session_data.get("confidence"),
                        session_data.get("secondary_label"),
                        session_data.get("gottman_risk"),
                        session_data.get("attachment_style"),
                        session_data.get("mrni_score"),
                        session_data.get("rlt_distress"),
                        session_data.get("incongruence_score"),
                        session_data.get("incongruence_phrase"),
                        session_data.get("flat_affect_score"),
                        session_data.get("brevity_index"),
                        session_data.get("pause_ratio"),
                        session_data.get("urgency_level"),
                        int(session_data.get("counseling_recommended", False)),
                        int(session_data.get("safety_triggered", False)),
                        session_data.get("cost_usd", 0.0),
                        session_data.get("model_used"),
                    ),
                )
                conn.commit()
                return cur.lastrowid

    def get_session(self, session_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM analysis_sessions WHERE session_id=?", (session_id,)
            ).fetchone()
            if row is None:
                return None
            cols = [d[0] for d in conn.execute("SELECT * FROM analysis_sessions LIMIT 0").description]
            return dict(zip(cols, row))

    def get_recent_sessions(self, limit: int = 20) -> List[dict]:
        with self._connect() as conn:
            cursor = conn.execute(
                "SELECT * FROM analysis_sessions ORDER BY created_at DESC LIMIT ?", (limit,)
            )
            cols = [d[0] for d in cursor.description]
            return [dict(zip(cols, row)) for row in cursor.fetchall()]

    def log_llm_cost(self, provider: str, model: str, task: str,
                     input_tok: int, output_tok: int, cost_usd: float):
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO llm_cost_log (logged_at,provider,model,task,input_tok,output_tok,cost_usd) VALUES (?,?,?,?,?,?,?)",
                    (datetime.utcnow().isoformat(), provider, model, task, input_tok, output_tok, cost_usd),
                )
                conn.commit()

    def get_cost_summary(self, days: int = 30) -> dict:
        cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT provider, SUM(cost_usd), SUM(input_tok), SUM(output_tok) "
                "FROM llm_cost_log WHERE logged_at > ? GROUP BY provider",
                (cutoff,),
            ).fetchall()
            total = conn.execute(
                "SELECT SUM(cost_usd) FROM llm_cost_log WHERE logged_at > ?", (cutoff,)
            ).fetchone()[0] or 0.0
        return {
            "total_usd": total,
            "by_provider": {r[0]: {"cost_usd": r[1], "input_tokens": r[2], "output_tokens": r[3]} for r in rows},
            "period_days": days,
        }

    def is_known_paper(self, sha256: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM knowledge_hashes WHERE sha256=?", (sha256,)).fetchone()
            return row is not None

    def mark_paper_known(self, sha256: str, title: str = ""):
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO knowledge_hashes (sha256, title, added_at) VALUES (?,?,?)",
                    (sha256, title, datetime.utcnow().isoformat()),
                )
                conn.commit()

    def get_known_paper_hashes(self) -> set:
        with self._connect() as conn:
            rows = conn.execute("SELECT sha256 FROM knowledge_hashes").fetchall()
            return {r[0] for r in rows}

    def get_stats(self) -> dict:
        with self._connect() as conn:
            total_sessions = conn.execute("SELECT COUNT(*) FROM analysis_sessions").fetchone()[0]
            total_papers = conn.execute("SELECT COUNT(*) FROM knowledge_hashes").fetchone()[0]
            cost_row = conn.execute("SELECT SUM(cost_usd) FROM llm_cost_log").fetchone()
            total_cost = cost_row[0] or 0.0
            label_dist = conn.execute(
                "SELECT behavior_label, COUNT(*) FROM analysis_sessions GROUP BY behavior_label"
            ).fetchall()
        return {
            "total_sessions": total_sessions,
            "known_papers": total_papers,
            "total_llm_cost_usd": total_cost,
            "label_distribution": {r[0]: r[1] for r in label_dist if r[0]},
        }
