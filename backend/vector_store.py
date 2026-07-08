"""
vector_store.py
Manages document chunk embeddings via NVIDIA NIM (nv-embedqa-e5-v5)
and similarity search via FAISS with a numpy fallback.
"""
import os
from typing import Any, Dict, List, Optional

import numpy as np
from openai import AsyncOpenAI

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("[vector_store] FAISS not found — using numpy fallback for similarity search.")


class VectorStore:
    # nv-embedqa-e5-v5 outputs 1024-dimensional vectors
    DIMENSION = 1024
    EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"

    def __init__(self):
        self.client = AsyncOpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.environ.get("NVIDIA_API_KEY", ""),
        )
        self.chunks: List[Dict] = []
        self.documents: dict[str, int] = {}   # filename → chunk count
        self._index: Optional[Any] = None     # faiss.IndexFlatIP
        self._np_embeddings: List[List[float]] = []  # fallback

    # ------------------------------------------------------------------
    async def embed(self, texts: List[str], input_type: str = "passage") -> np.ndarray:
        """Embed a list of texts using NVIDIA NIM; falls back to random vectors."""
        try:
            response = await self.client.embeddings.create(
                model=self.EMBEDDING_MODEL,
                input=texts,
                extra_body={"input_type": input_type, "truncate": "END"},
            )
            vecs = np.array([item.embedding for item in response.data], dtype=np.float32)
            return vecs
        except Exception as exc:
            print(f"[vector_store] Embedding error ({exc}) — using random fallback.")
            return np.random.rand(len(texts), self.DIMENSION).astype(np.float32)

    # ------------------------------------------------------------------
    async def add_chunks(self, chunks: List[Dict], filename: str):
        """Embed chunks and add them to the FAISS / numpy index."""
        if not chunks:
            return

        texts = [c["text"] for c in chunks]

        # Embed in batches of 10 to stay within API limits
        all_embs: List[np.ndarray] = []
        for i in range(0, len(texts), 10):
            batch = texts[i : i + 10]
            embs = await self.embed(batch, input_type="passage")
            all_embs.append(embs)

        embeddings = np.vstack(all_embs)
        # L2-normalise → inner-product == cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)

        # Always keep self._np_embeddings updated so remove_document can rebuild correctly
        self._np_embeddings.extend(embeddings.tolist())

        if FAISS_AVAILABLE:
            if self._index is None:
                self._index = faiss.IndexFlatIP(self.DIMENSION)
            self._index.add(embeddings)

        self.chunks.extend(chunks)
        self.documents[filename] = self.documents.get(filename, 0) + len(chunks)

    # ------------------------------------------------------------------
    async def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Return the top-k most relevant chunks for a query."""
        if not self.chunks:
            return []

        q_emb = await self.embed([query], input_type="query")
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-8)
        top_k = min(top_k, len(self.chunks))

        if FAISS_AVAILABLE and self._index is not None:
            scores, indices = self._index.search(q_emb, top_k)
            results = [
                {**self.chunks[idx], "score": float(score)}
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]
        else:
            all_embs = np.array(self._np_embeddings, dtype=np.float32)
            scores = np.dot(all_embs, q_emb[0])
            top_idx = np.argsort(scores)[::-1][:top_k]
            results = [
                {**self.chunks[i], "score": float(scores[i])} for i in top_idx
            ]

        # Clamp score to [0, 1] for display (cosine can be slightly > 1 due to float)
        for r in results:
            r["score"] = min(1.0, max(0.0, r["score"]))

        return results

    # ------------------------------------------------------------------
    async def search_with_embedding(self, q_emb: np.ndarray, top_k: int = 5) -> List[Dict]:
        """Run similarity search with a pre-computed, already-normalised query embedding."""
        if not self.chunks:
            return []
        top_k = min(top_k, len(self.chunks))

        if FAISS_AVAILABLE and self._index is not None:
            scores, indices = self._index.search(q_emb, top_k)
            results = [
                {**self.chunks[idx], "score": float(score)}
                for score, idx in zip(scores[0], indices[0])
                if idx >= 0
            ]
        else:
            all_embs = np.array(self._np_embeddings, dtype=np.float32)
            scores = np.dot(all_embs, q_emb[0])
            top_idx = np.argsort(scores)[::-1][:top_k]
            results = [
                {**self.chunks[i], "score": float(scores[i])} for i in top_idx
            ]

        for r in results:
            r["score"] = min(1.0, max(0.0, r["score"]))
        return results

    # ------------------------------------------------------------------
    def clear(self):
        self.chunks = []
        self.documents = {}
        self._index = None
        self._np_embeddings = []

    # ------------------------------------------------------------------
    def remove_document(self, filename: str) -> bool:
        """Remove all chunks for a specific document and rebuild the index."""
        if filename not in self.documents:
            return False

        # Filter out chunks belonging to this file
        kept_indices = [i for i, c in enumerate(self.chunks) if c["document"] != filename]
        self.chunks = [self.chunks[i] for i in kept_indices]
        del self.documents[filename]

        # Rebuild index from remaining embeddings
        if FAISS_AVAILABLE:
            if not kept_indices:
                self._index = None
            else:
                import faiss as _faiss
                kept_embs = np.array(
                    [self._np_embeddings[i] for i in kept_indices], dtype=np.float32
                ) if self._np_embeddings else np.zeros((0, self.DIMENSION), dtype=np.float32)
                self._index = _faiss.IndexFlatIP(self.DIMENSION)
                if len(kept_embs):
                    self._index.add(kept_embs)
        # Always rebuild numpy fallback list too
        self._np_embeddings = [self._np_embeddings[i] for i in kept_indices] if self._np_embeddings else []

        return True

    def get_document_list(self) -> List[Dict]:
        return [{"name": k, "chunks": v} for k, v in self.documents.items()]
