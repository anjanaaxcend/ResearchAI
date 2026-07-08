import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from agent import ResearchAgent

def test_parse_confidence():
    agent = ResearchAgent()
    assert agent._parse_confidence("Some text\nConfidence: HIGH") == 0.9
    assert agent._parse_confidence("Some text\nconfidence: medium") == 0.6
    assert agent._parse_confidence("Some text\nCONFIDENCE: LOW") == 0.3
    assert agent._parse_confidence("No confidence mention") == 0.6

def test_build_prompt():
    agent = ResearchAgent()
    results = [
        {"document": "doc1.txt", "score": 0.95, "text": "This is content one."},
        {"document": "doc2.txt", "score": 0.88, "text": "This is content two."}
    ]
    prompt = agent._build_prompt("What is gravity?", results)
    
    assert "What is gravity?" in prompt
    assert "[Source 1]" in prompt
    assert "doc1.txt" in prompt
    assert "0.95" in prompt
    assert "This is content one." in prompt
    
    assert "[Source 2]" in prompt
    assert "doc2.txt" in prompt
    assert "0.88" in prompt
    assert "This is content two." in prompt

def test_build_citations():
    agent = ResearchAgent()
    results = [
        {"document": "doc1.txt", "score": 0.95, "text": "This is content one."},
        {"document": "doc2.txt", "score": 0.88, "text": "This is content two."}
    ]
    citations = agent._build_citations(results, {1})
    
    assert len(citations) == 2
    assert citations[0]["id"] == 1
    assert citations[0]["document"] == "doc1.txt"
    assert citations[0]["cited"] is True
    assert citations[0]["relevance_score"] == 0.95
    
    assert citations[1]["id"] == 2
    assert citations[1]["document"] == "doc2.txt"
    assert citations[1]["cited"] is False
    assert citations[1]["relevance_score"] == 0.88

@pytest.mark.asyncio
async def test_suggest_questions_success(mock_agent):
    # Mock LLM response with clean JSON array
    mock_agent.client.chat.completions.create = AsyncMock(return_value=MagicMock(
        choices=[MagicMock(message=MagicMock(content='["Q1?", "Q2?", "Q3?"]'))]
    ))
    questions = await mock_agent.suggest_questions("transformers", "some answer")
    assert len(questions) == 3
    assert questions == ["Q1?", "Q2?", "Q3?"]

@pytest.mark.asyncio
async def test_suggest_questions_list_fallback(mock_agent):
    # Mock LLM response with numbered list
    mock_agent.client.chat.completions.create = AsyncMock(return_value=MagicMock(
        choices=[MagicMock(message=MagicMock(content="1. What is attention?\n2. What is BERT?\n3. What is GPT?"))]
    ))
    questions = await mock_agent.suggest_questions("transformers", "some answer")
    assert len(questions) == 3
    assert questions == ["What is attention?", "What is BERT?", "What is GPT?"]

@pytest.mark.asyncio
async def test_suggest_questions_error_fallback(mock_agent):
    # Mock LLM raising error
    mock_agent.client.chat.completions.create = AsyncMock(side_effect=Exception("API Error"))
    questions = await mock_agent.suggest_questions("transformers", "some answer")
    assert len(questions) == 3
    # Check that fallback questions are returned
    assert "attention" in questions[0].lower() or "attention" in questions[1].lower() or "attention" in questions[2].lower()

@pytest.mark.asyncio
async def test_research_no_docs(mock_agent):
    # If chunks list is empty
    mock_agent.vector_store.chunks = []
    res = await mock_agent.research("What is attention?")
    assert "No documents" in res["answer"]
    assert res["confidence"] == 0.0
    assert res["found_in_sources"] is False

@pytest.mark.asyncio
async def test_research_success(mock_agent):
    # Populate mock chunks
    mock_agent.vector_store.chunks = [{"text": "Transformers use self-attention", "document": "ai.txt"}]
    # Mock _cached_search to return results
    mock_search = AsyncMock(return_value=[
        {"text": "Transformers use self-attention", "document": "ai.txt", "score": 0.95}
    ])
    mock_agent._cached_search = mock_search
    
    res = await mock_agent.research("What is attention?")
    assert "test response" in res["answer"]
    assert res["confidence"] == 0.9
    assert res["found_in_sources"] is True
    assert len(res["citations"]) == 1
    assert res["citations"][0]["document"] == "ai.txt"
    assert res["citations"][0]["cited"] is True

@pytest.mark.asyncio
async def test_research_stream_success(mock_agent):
    # Populate mock chunks
    mock_agent.vector_store.chunks = [{"text": "Transformers use self-attention", "document": "ai.txt"}]
    mock_search = AsyncMock(return_value=[
        {"text": "Transformers use self-attention", "document": "ai.txt", "score": 0.95}
    ])
    mock_agent._cached_search = mock_search
    
    chunks_yielded = []
    async for sse_chunk in mock_agent.research_stream("What is attention?"):
        chunks_yielded.append(sse_chunk)
        
    assert len(chunks_yielded) > 0
    # The last chunk should contain the "done" event JSON
    assert "done" in chunks_yielded[-1]
    assert "test response" in chunks_yielded[-1]
