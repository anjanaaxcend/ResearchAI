"""
main.py
FastAPI application — Research Agent with Citations (NVIDIA NIM edition).
"""
import os

from dotenv import load_dotenv

load_dotenv()   # reads backend/.env

from fastapi import FastAPI, File, HTTPException, UploadFile, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional

from agent import ResearchAgent
from database import Database
from auth import get_current_user, create_jwt_token

# ── App setup ──────────────────────────────────────────────────────────
app = FastAPI(
    title="Research Agent API",
    description="AI-powered research assistant with citations — NVIDIA NIM",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singletons — live for the lifetime of the server process
agent = ResearchAgent()
db = Database()


@app.on_event("startup")
async def startup_event():
    """Startup initialization event."""
    print("[main] Backend started successfully. Waiting for user uploads.")



# ── Request / Response models ──────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    top_k: int = 5
    session_id: Optional[str] = None


class SuggestRequest(BaseModel):
    question: str
    answer: str


class AuthRequest(BaseModel):
    username: str
    password: str


# ── Routes ─────────────────────────────────────────────────────────────
@app.post("/api/auth/register")
async def register(req: AuthRequest):
    if not req.username.strip() or not req.password.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username and password cannot be empty."
        )
    success = db.create_user(req.username, req.password)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already exists."
        )
    return {"message": "User registered successfully."}


@app.post("/api/auth/login")
async def login(req: AuthRequest):
    authenticated = db.authenticate_user(req.username, req.password)
    if not authenticated:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_jwt_token({"sub": req.username})
    return {"access_token": token, "token_type": "bearer", "username": req.username}


@app.get("/api/health")
async def health():
    docs = agent.vector_store.get_document_list()
    return {
        "status": "ok",
        "documents": len(docs),
        "total_chunks": len(agent.vector_store.chunks),
        "model": agent.MODEL,
        "embedding_model": agent.vector_store.EMBEDDING_MODEL,
    }


@app.post("/api/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    username: str = Depends(get_current_user)
):
    results = []
    for file in files:
        if not file.filename:
            continue
        content = await file.read()
        result = await agent.add_document(file.filename, content)
        results.append(result)

    return {
        "uploaded": results,
        "total_chunks": len(agent.vector_store.chunks),
        "documents": agent.vector_store.get_document_list(),
    }


@app.post("/api/research")
async def research(
    req: QuestionRequest,
    username: str = Depends(get_current_user)
):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not agent.vector_store.chunks:
        raise HTTPException(
            status_code=400,
            detail="No documents loaded. Please upload source documents first.",
        )

    result = await agent.research(req.question, top_k=req.top_k)

    # Persist to session history
    sid = db.save_research(
        question=req.question,
        answer=result["answer"],
        citations=result["citations"],
        confidence=result["confidence"],
        found=result["found_in_sources"],
        session_id=req.session_id,
        username=username,
    )
    result["session_id"] = sid
    return result


@app.post("/api/research/stream")
async def research_stream(
    req: QuestionRequest,
    username: str = Depends(get_current_user)
):
    """Server-Sent Events endpoint — streams answer tokens as they are generated."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not agent.vector_store.chunks:
        raise HTTPException(
            status_code=400,
            detail="No documents loaded. Please upload source documents first.",
        )

    async def event_generator():
        import json as _json
        full_answer = ""
        citations = []
        found = True
        confidence = 0.6
        try:
            async for sse_chunk in agent.research_stream(req.question, top_k=req.top_k):
                # Parse the "done" event to persist to DB
                if '"type": "done"' in sse_chunk or '{"type": "done"' in sse_chunk:
                    try:
                        data = _json.loads(sse_chunk.removeprefix("data: ").strip())
                        full_answer = data.get("answer", "")
                        citations = data.get("citations", [])
                        found = data.get("found_in_sources", True)
                        confidence = data.get("confidence", 0.6)
                    except Exception:
                        pass
                yield sse_chunk

            # Persist after stream completes
            if full_answer:
                db.save_research(
                    question=req.question,
                    answer=full_answer,
                    citations=citations,
                    confidence=confidence,
                    found=found,
                    session_id=req.session_id,
                    username=username,
                )
        except Exception as exc:
            print(f"[main] event_generator error: {exc}")
            yield f"data: {_json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/documents")
async def list_documents(username: str = Depends(get_current_user)):
    return {"documents": agent.vector_store.get_document_list()}


@app.get("/api/documents/keywords")
async def document_keywords(username: str = Depends(get_current_user)):
    """Extract top keywords per document from stored chunks."""
    import re
    from collections import Counter

    STOPWORDS = {
        "the","a","an","and","or","but","in","on","at","to","for","of","with",
        "is","are","was","were","be","been","being","have","has","had","do","does",
        "did","will","would","could","should","may","might","shall","that","this",
        "it","its","as","by","from","into","through","during","before","after",
        "above","below","between","each","than","so","no","not","more","also",
        "can","their","they","which","when","who","what","how","if","then","there",
        "we","our","you","your","he","she","his","her","they","these","those","s",
        "all","other","such","about","up","out","over","under","again","further",
    }

    doc_keywords: dict = {}
    # Group chunks by document
    doc_chunks: dict = {}
    for chunk in agent.vector_store.chunks:
        doc = chunk.get("document", "unknown")
        doc_chunks.setdefault(doc, []).append(chunk.get("text", ""))

    for doc, texts in doc_chunks.items():
        full_text = " ".join(texts).lower()
        words = re.findall(r"\b[a-z]{4,}\b", full_text)
        counts = Counter(w for w in words if w not in STOPWORDS)
        top = [{"word": w, "count": c} for w, c in counts.most_common(10)]
        doc_keywords[doc] = top

    return {"keywords": doc_keywords}


@app.delete("/api/documents")
async def clear_documents(username: str = Depends(get_current_user)):
    agent.vector_store.clear()
    return {"message": "All documents cleared from memory."}


@app.delete("/api/documents/{filename}")
async def delete_document(
    filename: str,
    username: str = Depends(get_current_user)
):
    removed = agent.vector_store.remove_document(filename)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
    return {
        "message": f"'{filename}' removed.",
        "documents": agent.vector_store.get_document_list(),
        "total_chunks": len(agent.vector_store.chunks),
    }


@app.get("/api/sessions")
async def get_sessions(
    limit: int = 20,
    username: str = Depends(get_current_user)
):
    return {"sessions": db.get_sessions(limit, username=username)}


@app.get("/api/sessions/{session_id}")
async def get_session(
    session_id: str,
    username: str = Depends(get_current_user)
):
    session = db.get_session(session_id, username=username)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@app.post("/api/suggest")
async def suggest_questions(
    req: SuggestRequest,
    username: str = Depends(get_current_user)
):
    """Return 3 AI-generated follow-up research questions."""
    import datetime as _dt
    log_file = os.path.join(os.path.dirname(__file__), "suggest_debug.log")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n--- Suggest Call at {_dt.datetime.now()} ---\n")
        f.write(f"Question: '{req.question}'\n")
        f.write(f"Answer Length: {len(req.answer)}\n")
    try:
        if not req.question.strip() or not req.answer.strip():
            with open(log_file, "a", encoding="utf-8") as f:
                f.write("Validation failed: empty question or answer.\n")
            return {"questions": []}
        questions = await agent.suggest_questions(req.question, req.answer)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"Generated questions: {questions}\n")
        return {"questions": questions}
    except Exception as e:
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"Exception encountered: {e}\n")
        return {"questions": []}


# ── Entry point ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
