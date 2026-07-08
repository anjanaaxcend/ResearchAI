# 🔬 ResearchAI — Citation-Backed Research Agent
### Rooman AI Challenge — Junior AI Research Associate | 24-Hour Build

> **Agent chosen:** Research Agent (with Citations) — *Advanced*
> **Stack:** Next.js 14 · FastAPI · NVIDIA NIM · FAISS · SQLite

---

## What This Agent Does

> "My agent takes a question + source documents and produces a cited, synthesised answer — clearly stating when sources are insufficient."

ResearchAI is a full-stack RAG (Retrieval-Augmented Generation) system that:

1. Accepts PDF / DOCX / TXT source documents via drag-and-drop upload
2. Chunks and embeds them using **NVIDIA NIM `nv-embedqa-e5-v5`**
3. On each question, retrieves the top-k most relevant passages via **FAISS**
4. Sends a citation-aware prompt to **NVIDIA NIM `LLaMA 3.3 70B`**
5. Returns a structured answer with inline `[Source N]` citations
6. Persists every Q&A session to **SQLite** for history

---

## How This Tool Differs from ChatGPT, Gemini, and Claude

When you upload files to consumer AI platforms like ChatGPT, Gemini, or Claude, they treat the documents as general conversation background. This tool is built specifically as a **trusted document auditor**:

1. **Zero Guesswork (Clickable Proof):** Standard AI chatbots can hallucinate facts that sound correct but are completely made up. This tool strictly restricts the AI to the content of your uploaded files—if the answer isn't in your files, it will tell you. Every fact in the answer includes a clickable source tag that instantly lets you inspect the exact sentence in the document.
2. **Absolute Data Privacy:** General AI chatbots upload your sensitive PDFs or reports to external cloud servers, where they may be stored or used to train their models. This tool keeps your documents private, processing and indexing them locally.
3. **No Page or File Limits:** General chatbots will fail, crash, or start "forgetting" facts if you upload multiple massive documents or manuals. This tool scales easily to handle hundreds of pages because it splits files and only reads the relevant paragraphs needed to answer your specific question.

---

## Architecture

```
User Question
     │
     ▼
Next.js Frontend (port 3000)
     │  POST /api/research
     ▼
FastAPI Backend (port 8000)
     │
     ├─► DocumentProcessor  — parse PDF/DOCX/TXT → sentence-aware chunks
     │
     ├─► VectorStore        — embed chunks (NVIDIA NIM nv-embedqa-e5-v5)
     │                        store in FAISS IndexFlatIP
     │
     ├─► FAISS search       — top-k passages by cosine similarity
     │
     ├─► Agent (LLaMA 3.3)  — compose citation prompt → call NVIDIA NIM
     │
     └─► Database (SQLite)  — persist session + citations
```

---

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Frontend | Next.js 14 (App Router) + TypeScript | Fast SSR, type-safe |
| Styling | Vanilla CSS (glassmorphism) | No framework bloat |
| Backend | FastAPI + Uvicorn | Async, auto-docs at `/docs` |
| LLM | NVIDIA NIM `meta/llama-3.3-70b-instruct` | Enterprise-grade, NVIDIA ecosystem |
| Embeddings | NVIDIA NIM `nvidia/nv-embedqa-e5-v5` | RAG-optimised, same API key |
| Vector DB | FAISS IndexFlatIP | Local, no extra service needed |
| Storage | SQLite | Zero-config session history |
| Doc parsing | PyMuPDF (PDF), python-docx (DOCX) | Battle-tested parsers |

---

## Prerequisites

- Python 3.10+
- Node.js 18+
- **NVIDIA NIM API key** — get free credits at [build.nvidia.com](https://build.nvidia.com)

---

## Installation & Setup

### 1 — Clone / enter the project

```bash
cd "Rooman Technologies"
```

### 2 — Backend

```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3 — Set your NVIDIA API key

Edit `backend/.env`:
```
NVIDIA_API_KEY=nvapi-YOUR_KEY_HERE
```

Get a free key at → [https://build.nvidia.com](https://build.nvidia.com)
→ Sign in → Any model page → "Get API Key"

### 4 — Frontend

```bash
cd ../frontend
npm install
```

---

## Running the Agent

### Terminal 1 — Start the backend

```bash
cd backend
venv\Scripts\activate        # (Windows)
python main.py
```

Backend runs at: **http://localhost:8000**
Auto-docs at: **http://localhost:8000/docs**

### Terminal 2 — Start the frontend

```bash
cd frontend
npm run dev
```

Open: **http://localhost:3000**

---

## Using the Agent

1. **Upload documents** — drag-and-drop PDF/DOCX/TXT files into the sidebar, or click to browse. Sample documents are in `backend/sample_docs/`.
2. **Ask a question** — type in the research box or click a sample question chip.
3. **Read the cited answer** — click any `[Source N]` tag to highlight the corresponding source passage.
4. **Check citations** — each citation card shows the document, relevance score, and whether it was cited.

---

## Sample Inputs & Outputs

Using the included sample documents (`ai_fundamentals.txt`, `climate_change_report.txt`, `machine_learning_guide.txt`):

### Q1: What is the attention mechanism in transformers?
**Answer excerpt:**
> "The Transformer architecture, introduced in 2017, revolutionized NLP. Self-attention allows each token to weigh the importance of every other token [Source 1]. The attention score is computed as Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) × V [Source 1]. Multi-head attention runs multiple attention operations in parallel [Source 1]."
>
> **Confidence: HIGH**

### Q2: What are the main causes of climate change?
**Answer excerpt:**
> "The primary cause is burning of fossil fuels — coal, oil, and natural gas — which releases CO2 [Source 2]. Methane from livestock and landfills is 84× more potent than CO2 over 20 years [Source 2]. Deforestation is another major factor [Source 2]."
>
> **Confidence: HIGH**

### Q3: What is RLHF?
**Answer excerpt:**
> "Reinforcement Learning from Human Feedback (RLHF) involves training a reward model from human comparisons of model outputs, then using reinforcement learning to fine-tune the LLM to maximise rewards [Source 1]. This improves usefulness, harmlessness, and honesty [Source 1]."
>
> **Confidence: HIGH**

### Q4: How many moons does Jupiter have?
**Answer:**
> "⚠️ The provided sources do not contain sufficient information to answer this question."
>
> **Confidence: LOW**

*(Full sample Q&A with exact outputs saved in `sample_inputs_outputs.md`)*

---

## API Reference

All endpoints available at `http://localhost:8000/docs`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Backend status + model info |
| POST | `/api/upload` | Upload document files |
| POST | `/api/research` | Ask a research question |
| GET | `/api/documents` | List loaded documents |
| DELETE | `/api/documents` | Clear all documents from memory |
| GET | `/api/sessions` | Fetch research history |
| GET | `/api/sessions/{id}` | Fetch a specific session |

---

## Design Tradeoffs & Reasoning

### Why NVIDIA NIM over Groq / OpenAI?
- Same API key for **both LLM and embeddings** (`nv-embedqa-e5-v5` is purpose-built for RAG retrieval)
- Enterprise GPU-native inference — relevant signal for an AI Research Associate role
- OpenAI-compatible SDK means trivial swap if needed

### Why FAISS over a managed vector DB?
- Zero external services — runs fully locally
- `IndexFlatIP` with L2-normalised vectors gives exact cosine similarity
- Trade-off: in-memory only, lost on restart. For production → add persistence or use Qdrant/Weaviate

### Why sentence-level chunking with overlap?
- Splitting on `.!?` boundaries preserves semantic coherence better than fixed-character splits
- 100-char overlap ensures context isn't lost at chunk boundaries
- Trade-off: chunks may be unequal in size; alternative is semantic chunking via embedding similarity

### Why SQLite for history?
- Zero configuration, works everywhere, sufficient for demo scale
- Trade-off: no concurrent write support — for production use PostgreSQL

### What I'd improve with more time
1. **Streaming responses** — stream LLM tokens to the frontend for perceived speed
2. **Re-ranking** — add a cross-encoder re-ranker after FAISS retrieval for better passage selection
3. **Persistent vector index** — save/load FAISS index to disk so documents survive server restarts
4. **PDF page attribution** — cite specific page numbers, not just document names
5. **Multi-turn conversation** — maintain dialogue context across questions

---

## Project Structure

```
Rooman Technologies/
├── backend/
│   ├── main.py              ← FastAPI app + all routes
│   ├── agent.py             ← RAG pipeline + NVIDIA NIM LLM calls
│   ├── document_processor.py← PDF/DOCX/TXT parsing + chunking
│   ├── vector_store.py      ← NVIDIA NIM embeddings + FAISS index
│   ├── database.py          ← SQLite session persistence
│   ├── requirements.txt
│   ├── .env                 ← NVIDIA_API_KEY (create from .env.example)
│   ├── .env.example
│   └── sample_docs/
│       ├── ai_fundamentals.txt
│       ├── climate_change_report.txt
│       └── machine_learning_guide.txt
├── frontend/
│   ├── app/
│   │   ├── layout.tsx       ← Root layout + SEO metadata
│   │   ├── page.tsx         ← Main research UI (single-page app)
│   │   └── globals.css      ← Complete design system
│   ├── lib/
│   │   └── api.ts           ← Typed API client
│   └── .env.local           ← NEXT_PUBLIC_API_URL
├── sample_inputs_outputs.md
└── README.md
```

---

*Built for the Rooman Technologies 24-Hour AI Agent Challenge — Junior AI Research Associate*
*NVIDIA NIM · LLaMA 3.3 70B · RAG · FAISS · Next.js · FastAPI*
