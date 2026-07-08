import pytest
import numpy as np
from unittest.mock import MagicMock, AsyncMock, patch
from vector_store import VectorStore
import vector_store as vs_module

@pytest.mark.asyncio
async def test_vector_store_embed(mock_openai_client):
    store = VectorStore()
    store.client = mock_openai_client
    
    vecs = await store.embed(["hello", "world"])
    assert isinstance(vecs, np.ndarray)
    assert vecs.shape == (2, 1024)
    # verify client was called
    mock_openai_client.embeddings.create.assert_called_once()

@pytest.mark.asyncio
async def test_vector_store_add_chunks(mock_openai_client):
    store = VectorStore()
    store.client = mock_openai_client
    
    chunks = [
        {"text": "chunk one", "chunk_index": 0, "document": "doc1.txt"},
        {"text": "chunk two", "chunk_index": 1, "document": "doc1.txt"}
    ]
    await store.add_chunks(chunks, "doc1.txt")
    
    assert len(store.chunks) == 2
    assert store.documents == {"doc1.txt": 2}
    assert len(store._np_embeddings) == 2
    if vs_module.FAISS_AVAILABLE:
        assert store._index is not None
        assert store._index.ntotal == 2

@pytest.mark.asyncio
async def test_vector_store_search_faiss(mock_openai_client):
    if not vs_module.FAISS_AVAILABLE:
        pytest.skip("FAISS not available, skipping FAISS search test")
        
    store = VectorStore()
    store.client = mock_openai_client
    
    chunks = [
        {"text": "Apple is a fruit", "chunk_index": 0, "document": "doc1.txt"},
        {"text": "Banana is yellow", "chunk_index": 1, "document": "doc1.txt"}
    ]
    await store.add_chunks(chunks, "doc1.txt")
    
    results = await store.search("Apple", top_k=1)
    assert len(results) == 1
    assert "score" in results[0]
    assert 0.0 <= results[0]["score"] <= 1.0

@pytest.mark.asyncio
async def test_vector_store_search_numpy(mock_openai_client):
    # Force FAISS to be unavailable to test numpy path
    with patch("vector_store.FAISS_AVAILABLE", False):
        store = VectorStore()
        store.client = mock_openai_client
        
        chunks = [
            {"text": "Apple is a fruit", "chunk_index": 0, "document": "doc1.txt"},
            {"text": "Banana is yellow", "chunk_index": 1, "document": "doc1.txt"}
        ]
        await store.add_chunks(chunks, "doc1.txt")
        
        results = await store.search("Apple", top_k=1)
        assert len(results) == 1
        assert "score" in results[0]
        assert 0.0 <= results[0]["score"] <= 1.0

@pytest.mark.asyncio
async def test_vector_store_remove_document(mock_openai_client):
    store = VectorStore()
    store.client = mock_openai_client
    
    await store.add_chunks([{"text": "doc1 chunk", "chunk_index": 0, "document": "doc1.txt"}], "doc1.txt")
    await store.add_chunks([{"text": "doc2 chunk", "chunk_index": 0, "document": "doc2.txt"}], "doc2.txt")
    
    assert len(store.chunks) == 2
    assert "doc1.txt" in store.documents
    assert "doc2.txt" in store.documents
    
    # Remove doc1
    removed = store.remove_document("doc1.txt")
    assert removed is True
    assert len(store.chunks) == 1
    assert "doc1.txt" not in store.documents
    assert "doc2.txt" in store.documents
    assert len(store._np_embeddings) == 1
    
    # Remove non-existent doc
    removed_fake = store.remove_document("nonexistent.txt")
    assert removed_fake is False

@pytest.mark.asyncio
async def test_vector_store_clear(mock_openai_client):
    store = VectorStore()
    store.client = mock_openai_client
    await store.add_chunks([{"text": "doc1 chunk", "chunk_index": 0, "document": "doc1.txt"}], "doc1.txt")
    
    store.clear()
    assert len(store.chunks) == 0
    assert len(store.documents) == 0
    assert store._index is None
    assert len(store._np_embeddings) == 0

def test_vector_store_get_document_list(mock_openai_client):
    store = VectorStore()
    store.documents = {"doc1.txt": 5, "doc2.txt": 3}
    doc_list = store.get_document_list()
    
    assert len(doc_list) == 2
    # Convert list of dicts to a dict for easy testing
    doc_dict = {d["name"]: d["chunks"] for d in doc_list}
    assert doc_dict["doc1.txt"] == 5
    assert doc_dict["doc2.txt"] == 3
