import pytest
import sys
import os
import numpy as np
from unittest.mock import AsyncMock, MagicMock

# Add backend directory to sys.path
backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

# Ensure NVIDIA_API_KEY environment variable is dummy-set for tests
os.environ["NVIDIA_API_KEY"] = "test_nvidia_api_key"

@pytest.fixture
def temp_db_path(tmp_path):
    """Fixture that provides a temporary path for the SQLite database."""
    db_file = tmp_path / "test_research_history.db"
    return str(db_file)

@pytest.fixture
def temp_db(temp_db_path):
    """Fixture that provides a Database instance using the temp database file."""
    from database import Database
    db = Database(db_path=temp_db_path)
    return db

@pytest.fixture
def mock_openai_client():
    """Fixture that builds a fully mocked AsyncOpenAI client."""
    client = MagicMock()
    
    # 1. Mock embeddings
    async def mock_embeddings_create(*args, **kwargs):
        input_texts = kwargs.get("input", [])
        if isinstance(input_texts, str):
            input_texts = [input_texts]
        mock_data = []
        for text in input_texts:
            item = MagicMock()
            # Deterministic pseudo-embedding of size 1024
            vec = np.zeros(1024, dtype=np.float32)
            char_sum = sum(ord(c) for c in text)
            vec[0] = float(char_sum % 100) / 100.0
            vec[1] = 1.0 - vec[0]
            # Normalise
            vec = vec / (np.linalg.norm(vec) + 1e-8)
            item.embedding = vec.tolist()
            mock_data.append(item)
        res = MagicMock()
        res.data = mock_data
        return res

    client.embeddings = MagicMock()
    client.embeddings.create = AsyncMock(side_effect=mock_embeddings_create)

    # 2. Mock chat completions (standard and streaming)
    async def mock_completions_create(*args, **kwargs):
        stream_requested = kwargs.get("stream", False)
        if stream_requested:
            # Return an async generator to simulate streaming response
            async def async_generator():
                chunks_to_send = [
                    "This", " is", " a", " test", " response", " based", " on", " the", 
                    " provided", " sources", " [Source 1].", "\nConfidence:", " HIGH"
                ]
                for text in chunks_to_send:
                    chunk = MagicMock()
                    chunk.choices = [MagicMock()]
                    chunk.choices[0].delta.content = text
                    yield chunk
            return async_generator()
        else:
            # Return a standard single completion response
            choice = MagicMock()
            choice.message.content = (
                "This is a test response based on the provided sources [Source 1].\n"
                "Confidence: HIGH"
            )
            res = MagicMock()
            res.choices = [choice]
            return res

    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=mock_completions_create)

    return client

@pytest.fixture
def mock_agent(mock_openai_client, temp_db_path):
    """Fixture that provides a ResearchAgent instance with mocked client and database."""
    from agent import ResearchAgent
    agent = ResearchAgent()
    # Replace client
    agent.client = mock_openai_client
    agent.vector_store.client = mock_openai_client
    return agent

@pytest.fixture
def test_app_client(mock_agent, temp_db):
    """Fixture that provides a FastAPI TestClient with mocked agent and database singletons."""
    import main
    from fastapi.testclient import TestClient
    from auth import get_current_user
    
    # Store originals
    orig_agent = main.agent
    orig_db = main.db
    
    # Inject mocked dependencies
    main.agent = mock_agent
    main.db = temp_db
    
    # Override authentication dependency during testing
    main.app.dependency_overrides[get_current_user] = lambda: "test_user"
    
    # Create test client
    client = TestClient(main.app)
    yield client
    
    # Restore overrides and originals
    main.app.dependency_overrides.pop(get_current_user, None)
    main.agent = orig_agent
    main.db = orig_db
