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
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username    TEXT PRIMARY KEY,
                    password    TEXT NOT NULL
                )
                """
            )
            # Schema upgrade: Add username column to research_sessions if it does not exist
            try:
                conn.execute("ALTER TABLE research_sessions ADD COLUMN username TEXT")
            except sqlite3.OperationalError:
                # Column already exists
                pass
            conn.commit()

    # ------------------------------------------------------------------
    def hash_password(self, password: str) -> str:
        """Hash password using PBKDF2-HMAC-SHA256 with urandom salt."""
        import os
        import hashlib
        salt = os.urandom(16)
        db_hash = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, 100000)
        return salt.hex() + ":" + db_hash.hex()

    def verify_password(self, stored_password: str, provided_password: str) -> bool:
        """Verify PBKDF2 hashed password."""
        import hmac
        import hashlib
        try:
            salt_hex, hash_hex = stored_password.split(":")
            salt = bytes.fromhex(salt_hex)
            db_hash = bytes.fromhex(hash_hex)
            new_hash = hashlib.pbkdf2_hmac('sha256', provided_password.encode('utf-8'), salt, 100000)
            return hmac.compare_digest(db_hash, new_hash)
        except Exception:
            return False

    # ------------------------------------------------------------------
    def create_user(self, username: str, password: str) -> bool:
        """Register a new user in the database."""
        hashed = self.hash_password(password)
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT INTO users (username, password) VALUES (?, ?)",
                    (username.strip(), hashed)
                )
                conn.commit()
            return True
        except sqlite3.IntegrityError:
            # User already exists
            return False

    def authenticate_user(self, username: str, password: str) -> bool:
        """Check if username and password credentials are valid."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT password FROM users WHERE username = ?",
                (username.strip(),)
            ).fetchone()
        if not row:
            return False
        return self.verify_password(row[0], password)

    # ------------------------------------------------------------------
    def save_research(
        self,
        question: str,
        answer: str,
        citations: List,
        confidence: float = 0.0,
        found: bool = True,
        session_id: Optional[str] = None,
        username: Optional[str] = None,
    ) -> str:
        sid = session_id or str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO research_sessions (id, question, answer, citations, confidence, found, created_at, username)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (
                    sid,
                    question,
                    answer,
                    json.dumps(citations),
                    confidence,
                    int(found),
                    datetime.now().isoformat(),
                    username,
                ),
            )
            conn.commit()
        return sid

    # ------------------------------------------------------------------
    def get_sessions(self, limit: int = 20, username: Optional[str] = None) -> List[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if username:
                rows = conn.execute(
                    "SELECT * FROM research_sessions WHERE username = ? ORDER BY created_at DESC LIMIT ?",
                    (username, limit),
                ).fetchall()
            else:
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
    def get_session(self, session_id: str, username: Optional[str] = None) -> Optional[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            if username:
                row = conn.execute(
                    "SELECT * FROM research_sessions WHERE id = ? AND username = ?",
                    (session_id, username),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM research_sessions WHERE id = ?", (session_id,)
                ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["citations"] = json.loads(d.get("citations") or "[]")
        return d
