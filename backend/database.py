"""
database.py
SQLite-backed session history for research Q&A.
"""
import json
import sqlite3
import uuid
from datetime import datetime
from typing import Dict, List, Optional


class Database:
    def __init__(self, db_path: str = "research_history.db"):
        self.db_path = db_path
        self._init_db()

    # ------------------------------------------------------------------
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_sessions (
                    id          TEXT PRIMARY KEY,
                    question    TEXT NOT NULL,
                    answer      TEXT NOT NULL,
                    citations   TEXT,
                    confidence  REAL DEFAULT 0.0,
                    found       INTEGER DEFAULT 1,
                    created_at  TEXT
                )
                """
            )
            conn.commit()

    # ------------------------------------------------------------------
    def save_research(
        self,
        question: str,
        answer: str,
        citations: List,
        confidence: float = 0.0,
        found: bool = True,
        session_id: Optional[str] = None,
    ) -> str:
        sid = session_id or str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO research_sessions VALUES (?,?,?,?,?,?,?)",
                (
                    sid,
                    question,
                    answer,
                    json.dumps(citations),
                    confidence,
                    int(found),
                    datetime.now().isoformat(),
                ),
            )
            conn.commit()
        return sid

    # ------------------------------------------------------------------
    def get_sessions(self, limit: int = 20) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM research_sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["citations"] = json.loads(d.get("citations") or "[]")
            result.append(d)
        return result

    # ------------------------------------------------------------------
    def get_session(self, session_id: str) -> Optional[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM research_sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["citations"] = json.loads(d.get("citations") or "[]")
        return d
