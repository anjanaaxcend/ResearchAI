import pytest
import json
from unittest.mock import AsyncMock, MagicMock

def test_health_endpoint(test_app_client, mock_agent):
    mock_agent.vector_store.documents = {"test.txt": 3}
    mock_agent.vector_store.chunks = [1, 2, 3]
    
    response = test_app_client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["documents"] == 1
    assert data["total_chunks"] == 3

def test_list_documents_endpoint(test_app_client, mock_agent):
    mock_agent.vector_store.documents = {"test.txt": 3}
    response = test_app_client.get("/api/documents")
    assert response.status_code == 200
    data = response.json()
    assert len(data["documents"]) == 1
    assert data["documents"][0]["name"] == "test.txt"

def test_delete_documents_endpoint(test_app_client, mock_agent):
    response = test_app_client.delete("/api/documents")
    assert response.status_code == 200
    assert response.json()["message"] == "All documents cleared from memory."

def test_delete_document_by_name(test_app_client, mock_agent):
    mock_agent.vector_store.remove_document = MagicMock(return_value=True)
    mock_agent.vector_store.documents = {}
    mock_agent.vector_store.chunks = []
    
    response = test_app_client.delete("/api/documents/test.txt")
    assert response.status_code == 200
    assert "removed" in response.json()["message"]
    
    # Non existent
    mock_agent.vector_store.remove_document = MagicMock(return_value=False)
    response = test_app_client.delete("/api/documents/fake.txt")
    assert response.status_code == 404

def test_upload_endpoint(test_app_client, mock_agent):
    mock_agent.add_document = AsyncMock(return_value={"filename": "test.txt", "chunks": 2, "status": "success"})
    mock_agent.vector_store.chunks = [1, 2]
    mock_agent.vector_store.documents = {"test.txt": 2}
    
    files = {"files": ("test.txt", b"dummy content", "text/plain")}
    response = test_app_client.post("/api/upload", files=files)
    assert response.status_code == 200
    data = response.json()
    assert "uploaded" in data
    assert data["total_chunks"] == 2

def test_research_endpoint_validation(test_app_client, mock_agent):
    # Empty question
    response = test_app_client.post("/api/research", json={"question": ""})
    assert response.status_code == 400
    assert "Question cannot be empty" in response.json()["detail"]
    
    # No documents loaded
    mock_agent.vector_store.chunks = []
    response = test_app_client.post("/api/research", json={"question": "What is AI?"})
    assert response.status_code == 400
    assert "No documents loaded" in response.json()["detail"]

def test_research_endpoint_success(test_app_client, mock_agent, temp_db):
    mock_agent.vector_store.chunks = [1]
    mock_agent.research = AsyncMock(return_value={
        "answer": "This is the answer [Source 1].",
        "citations": [{"id": 1, "document": "test.txt", "passage": "text", "relevance_score": 0.9, "cited": True}],
        "confidence": 0.9,
        "found_in_sources": True,
        "sources_searched": 1
    })
    
    response = test_app_client.post("/api/research", json={"question": "What is AI?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert data["confidence"] == 0.9
    assert "session_id" in data
    
    # Verify it was saved in DB
    sessions = temp_db.get_sessions()
    assert len(sessions) == 1
    assert sessions[0]["question"] == "What is AI?"

def test_research_stream_endpoint(test_app_client, mock_agent):
    mock_agent.vector_store.chunks = [1]
    response = test_app_client.post("/api/research/stream", json={"question": "What is AI?"})
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    lines = response.text.split("\n")
    assert any("data:" in line for line in lines)

def test_sessions_endpoints(test_app_client, temp_db):
    sid = temp_db.save_research("Q", "A", [], session_id="session1", username="test_user")
    
    # List sessions
    response = test_app_client.get("/api/sessions")
    assert response.status_code == 200
    assert len(response.json()["sessions"]) == 1
    
    # Get session details
    response = test_app_client.get(f"/api/sessions/{sid}")
    assert response.status_code == 200
    assert response.json()["question"] == "Q"
    
    # 404 for fake session
    response = test_app_client.get("/api/sessions/fake-session")
    assert response.status_code == 404

def test_suggest_endpoint(test_app_client, mock_agent):
    mock_agent.suggest_questions = AsyncMock(return_value=["Q1?", "Q2?", "Q3?"])
    
    response = test_app_client.post("/api/suggest", json={"question": "Q", "answer": "A"})
    assert response.status_code == 200
    data = response.json()
    assert data["questions"] == ["Q1?", "Q2?", "Q3?"]

def test_document_keywords_endpoint(test_app_client, mock_agent):
    mock_agent.vector_store.chunks = [
        {"document": "doc1.txt", "text": "This is a document about machine learning. Machine learning is great."},
        {"document": "doc2.txt", "text": "This is a document about climate change and carbon emissions."}
    ]
    
    response = test_app_client.get("/api/documents/keywords")
    assert response.status_code == 200
    data = response.json()
    assert "keywords" in data
    assert "doc1.txt" in data["keywords"]
    assert "doc2.txt" in data["keywords"]
    
    # Keywords count checks
    doc1_kws = [item["word"] for item in data["keywords"]["doc1.txt"]]
    assert "learning" in doc1_kws or "machine" in doc1_kws

def test_auth_register_and_login_flow(test_app_client, temp_db):
    # 1. Register user
    reg_response = test_app_client.post("/api/auth/register", json={"username": "bob", "password": "securepassword123"})
    assert reg_response.status_code == 200
    assert "registered successfully" in reg_response.json()["message"]
    
    # 2. Login user successfully
    login_response = test_app_client.post("/api/auth/login", json={"username": "bob", "password": "securepassword123"})
    assert login_response.status_code == 200
    login_data = login_response.json()
    assert "access_token" in login_data
    assert login_data["username"] == "bob"
    
    # 3. Login with wrong password
    bad_login = test_app_client.post("/api/auth/login", json={"username": "bob", "password": "wrongpassword"})
    assert bad_login.status_code == 401
    
    # 4. Register duplicate user
    dup_reg = test_app_client.post("/api/auth/register", json={"username": "bob", "password": "anotherpassword"})
    assert dup_reg.status_code == 400
    assert "already exists" in dup_reg.json()["detail"]

def test_auth_enforced_when_not_overridden(test_app_client):
    import main
    from auth import get_current_user
    
    # Temporarily remove dependency override
    main.app.dependency_overrides.pop(get_current_user, None)
    
    try:
        # Accessing protected endpoint without Bearer header should fail with 403 Forbidden (by HTTPBearer)
        response = test_app_client.get("/api/documents")
        assert response.status_code == 403
    finally:
        # Restore dependency override
        main.app.dependency_overrides[get_current_user] = lambda: "test_user"

