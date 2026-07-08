import pytest
import sqlite3
from database import Database

def test_database_init(temp_db):
    # Verify DB initialization and table existence
    assert temp_db.db_path.endswith(".db")
    with sqlite3.connect(temp_db.db_path) as conn:
        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='research_sessions'")
        table = cursor.fetchone()
        assert table is not None
        assert table[0] == "research_sessions"

def test_save_and_get_session(temp_db):
    question = "What is gravity?"
    answer = "It is a force."
    citations = [{"id": 1, "document": "physics.txt", "passage": "Gravity attracts.", "relevance_score": 0.95, "cited": True}]
    
    # Save session
    sid = temp_db.save_research(
        question=question,
        answer=answer,
        citations=citations,
        confidence=0.9,
        found=True
    )
    assert isinstance(sid, str)
    assert len(sid) > 0
    
    # Get session
    session = temp_db.get_session(sid)
    assert session is not None
    assert session["id"] == sid
    assert session["question"] == question
    assert session["answer"] == answer
    assert session["confidence"] == 0.9
    assert session["found"] == 1
    assert len(session["citations"]) == 1
    assert session["citations"][0]["document"] == "physics.txt"

def test_save_with_provided_session_id(temp_db):
    custom_sid = "my-custom-session-id"
    sid = temp_db.save_research(
        question="Test",
        answer="Ans",
        citations=[],
        session_id=custom_sid
    )
    assert sid == custom_sid
    
    session = temp_db.get_session(custom_sid)
    assert session is not None
    assert session["id"] == custom_sid

def test_get_sessions_list(temp_db):
    temp_db.save_research("Q1", "A1", [], session_id="s1")
    temp_db.save_research("Q2", "A2", [], session_id="s2")
    
    sessions = temp_db.get_sessions()
    assert len(sessions) == 2
    # Check ordering (descending by created_at, so latest inserted is first)
    assert sessions[0]["id"] == "s2"
    assert sessions[1]["id"] == "s1"

def test_get_nonexistent_session(temp_db):
    session = temp_db.get_session("nonexistent-id")
    assert session is None
