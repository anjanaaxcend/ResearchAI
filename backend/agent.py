"""
agent.py
Core RAG research agent.
Retrieves relevant passages, composes a citation-aware prompt, and returns
a structured answer with source citations.
"""
import json
import os
import re
from typing import Any, AsyncIterator, Dict, List

from openai import AsyncOpenAI

from document_processor import DocumentProcessor
from vector_store import VectorStore


SYSTEM_PROMPT = """You are a precise academic research assistant.

Your sole job is to answer the user's question using ONLY the source passages provided below.

Rules you MUST follow:
1. Cite every factual claim with inline [Source N] tags — e.g. "Transformers rely on self-attention [Source 1]."
2. If multiple sources support a single claim, cite all of them: [Source 1][Source 3].
3. Do NOT invent or infer information that is not explicitly in the sources.
4. If the provided sources do not contain enough information, respond with:
   "⚠️ The provided sources do not contain sufficient information to answer this question."
5. Structure your answer in clear paragraphs.
6. At the very end, add exactly one line: "Confidence: HIGH", "Confidence: MEDIUM", or "Confidence: LOW"
   — based on how completely the sources cover the question."""


class ResearchAgent:
    MODEL = "meta/llama-3.1-8b-instruct"
    MAX_TOKENS = 1000          # reduced from 1800 → faster generation
    CACHE_SIZE = 64            # remember last N query embeddings

    def __init__(self):
        self.client = AsyncOpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.environ.get("NVIDIA_API_KEY", ""),
        )
        self.processor = DocumentProcessor()
        self.vector_store = VectorStore()
        # Simple LRU cache: {query_text: embedding_array}
        self._embed_cache: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    async def add_document(self, filename: str, content: bytes) -> Dict:
        chunks = self.processor.process(filename, content)
        await self.vector_store.add_chunks(chunks, filename)
        return {"filename": filename, "chunks": len(chunks), "status": "success"}

    # ------------------------------------------------------------------
    def _build_prompt(self, question: str, results: List[Dict]) -> str:
        context_parts: List[str] = []
        for i, r in enumerate(results, 1):
            context_parts.append(
                f"[Source {i}] — Document: «{r['document']}» | "
                f"Relevance: {r['score']:.2f}\n{r['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)
        return (
            f"Question: {question}\n\n"
            f"Source Passages:\n\n{context}\n\n"
            "Please answer the question using ONLY the above sources, "
            "with inline [Source N] citations."
        )

    def _build_citations(self, results: List[Dict], cited_nums: set) -> List[Dict]:
        citations: List[Dict] = []
        for i, r in enumerate(results, 1):
            passage = r["text"]
            citations.append(
                {
                    "id": i,
                    "document": r["document"],
                    "passage": passage[:400] + "…" if len(passage) > 400 else passage,
                    "relevance_score": round(r["score"], 3),
                    "cited": i in cited_nums,
                }
            )
        return citations

    def _parse_confidence(self, text: str) -> float:
        confidence_map = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}
        for level, score in confidence_map.items():
            if re.search(rf"Confidence:\s*{level}", text, re.IGNORECASE):
                return score
        return 0.6

    # ------------------------------------------------------------------
    async def _cached_search(self, question: str, top_k: int) -> List[Dict]:
        """Search with a simple in-memory query embedding cache."""
        import numpy as np
        cache_key = question.strip().lower()
        if cache_key in self._embed_cache:
            q_emb = self._embed_cache[cache_key]
        else:
            q_emb = await self.vector_store.embed([question], input_type="query")
            q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-8)
            # Evict oldest entry if cache is full
            if len(self._embed_cache) >= self.CACHE_SIZE:
                oldest = next(iter(self._embed_cache))
                del self._embed_cache[oldest]
            self._embed_cache[cache_key] = q_emb
        return await self.vector_store.search_with_embedding(q_emb, top_k=top_k)

    # ------------------------------------------------------------------
    async def research(self, question: str, top_k: int = 5) -> Dict[str, Any]:
        results = await self._cached_search(question, top_k=top_k)

        if not results:
            return {
                "answer": "⚠️ No documents are loaded. Please upload source documents first.",
                "citations": [],
                "found_in_sources": False,
                "confidence": 0.0,
                "sources_searched": 0,
            }

        user_prompt = self._build_prompt(question, results)

        response = await self.client.chat.completions.create(
            model=self.MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=self.MAX_TOKENS,
        )

        answer_text: str = response.choices[0].message.content or ""
        cited_nums = {int(m) for m in re.findall(r"\[Source\s*(\d+)\]", answer_text)}
        confidence = self._parse_confidence(answer_text)
        found_in_sources = "do not contain" not in answer_text.lower()
        citations = self._build_citations(results, cited_nums)

        return {
            "answer": answer_text,
            "citations": citations,
            "found_in_sources": found_in_sources,
            "confidence": confidence,
            "sources_searched": len(results),
        }

    # ------------------------------------------------------------------
    async def research_stream(self, question: str, top_k: int = 5) -> AsyncIterator[str]:
        """Yield SSE-formatted chunks: token deltas first, then a final JSON payload."""
        results = await self._cached_search(question, top_k=top_k)

        if not results:
            payload = json.dumps({
                "type": "done",
                "answer": "⚠️ No documents loaded. Please upload source documents first.",
                "citations": [], "found_in_sources": False,
                "confidence": 0.0, "sources_searched": 0,
            })
            yield f"data: {payload}\n\n"
            return

        user_prompt = self._build_prompt(question, results)
        full_text = ""

        try:
            stream = await self.client.chat.completions.create(
                model=self.MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=self.MAX_TOKENS,
                stream=True,
            )

            async for chunk in stream:
                if not chunk.choices:   # keep-alive / terminator chunk — skip
                    continue
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    full_text += delta
                    yield f"data: {json.dumps({'type': 'token', 'delta': delta})}\n\n"

        except Exception as exc:
            print(f"[agent] Stream error: {exc}")
            error_payload = json.dumps({
                "type": "error",
                "message": str(exc),
            })
            yield f"data: {error_payload}\n\n"
            return

        # After streaming finishes, send the structured metadata
        cited_nums = {int(m) for m in re.findall(r"\[Source\s*(\d+)\]", full_text)}
        confidence = self._parse_confidence(full_text)
        found_in_sources = "do not contain" not in full_text.lower()
        citations = self._build_citations(results, cited_nums)

        payload = json.dumps({
            "type": "done",
            "answer": full_text,
            "citations": citations,
            "found_in_sources": found_in_sources,
            "confidence": confidence,
            "sources_searched": len(results),
        })
        yield f"data: {payload}\n\n"

    # ------------------------------------------------------------------
    async def suggest_questions(self, question: str, answer: str) -> List[str]:
        """Generate 3 follow-up research questions based on the Q&A."""
        # Generic semantic fallbacks based on query keywords
        q_lower = question.lower()
        if "transformer" in q_lower or "attention" in q_lower or "llm" in q_lower or "model" in q_lower:
            fallback = [
                "How do attention mechanisms scale to longer sequence lengths?",
                "What are the key trade-offs between self-attention and recurrent architectures?",
                "How do multi-head attention heads capture different semantic relationships?"
            ]
        elif "climate" in q_lower or "carbon" in q_lower or "warming" in q_lower or "environmental" in q_lower:
            fallback = [
                "What are the primary policy mechanisms used to reduce greenhouse gas emissions?",
                "How do climate models estimate the impact of feedforward loops?",
                "What role does renewable energy play in mitigating long-term climate risks?"
            ]
        elif "machine learning" in q_lower or "supervised" in q_lower or "learning" in q_lower:
            fallback = [
                "What are the primary differences in data requirements between supervised and unsupervised learning?",
                "How do neural networks handle overfitting during the training phase?",
                "What are the practical use cases where unsupervised learning is preferred?"
            ]
        else:
            fallback = [
                "What are the key limitations of the methodology discussed in the sources?",
                "Are there alternative theories or frameworks that explain these findings?",
                "What are the practical applications or real-world impacts of this research?"
            ]

        try:
            prompt = (
                f"Original question: {question}\n\n"
                f"Answer summary: {answer[:600]}\n\n"
                "Generate exactly 3 concise follow-up research questions that a researcher "
                "would naturally want to ask next. Return ONLY a JSON array of 3 strings, "
                "no explanation. Example: [\"Question 1?\", \"Question 2?\", \"Question 3?\"]"
            )
            response = await self.client.chat.completions.create(
                model=self.MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=200,
            )
            raw = response.choices[0].message.content or ""
            raw = raw.strip()

            # Try parsing JSON array
            match = re.search(r'\[.*?\]', raw, re.DOTALL)
            if match:
                try:
                    questions = json.loads(match.group())
                    if isinstance(questions, list) and len(questions) > 0:
                        parsed = [str(q).strip() for q in questions if str(q).strip()]
                        if len(parsed) >= 3:
                            return parsed[:3]
                except Exception:
                    pass

            # Fallback: Extract list items (e.g. "1. ...", "- ...", etc.)
            questions = []
            for line in raw.split("\n"):
                line = line.strip()
                if not line:
                    continue
                # Clean up numbering list prefixes
                line_clean = re.sub(r'^(?:\d+\.|\*|-)\s*', '', line).strip()
                # Clean up surrounding quotes
                line_clean = re.sub(r'^["\']|["\']$', '', line_clean).strip()
                if line_clean.endswith('?') or len(line_clean) > 15:
                    questions.append(line_clean)
            
            if len(questions) >= 3:
                return questions[:3]

        except Exception as exc:
            print(f"[agent] suggest_questions error: {exc}")

        # Return fallback if LLM failed or response was unparseable
        return fallback

