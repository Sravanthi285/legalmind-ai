# LegalMind AI — Enterprise RAG Knowledge Assistant

An enterprise **Retrieval-Augmented Generation (RAG)** platform that transforms legal and organizational documents (`PDF`, `DOCX`, `TXT`, `MD`, and web URLs) into fast, accurate, and **source-cited** answers — secured with server-side role-based access control and real-time guardrails.

### Why It Is Efficient & Reliable
- **Higher accuracy than naive vector search:** Combines **BM25** (exact clause/ID/acronym matching) with **Qdrant dense vectors** via **Reciprocal Rank Fusion (RRF)**, followed by a **cross-encoder reranker** (`ms-marco-MiniLM-L-6-v2`) to surface the most relevant passages first.
- **Fast & lightweight runtime:** Uses **ONNX (`FastEmbed`)** instead of heavy PyTorch (~10× lighter memory footprint, sub-25 ms local retrieval), **TTL response caching** for instant repeat queries, and **SSE token streaming** with automatic **Groq → Gemini** failover.
- **Trustworthy & secure by design:** Enforces **JWT RBAC** directly inside vector & keyword search filters before any chunk reaches the LLM, blocks adversarial queries with a two-layer **prompt-injection guard** (heuristics + Groq Prompt Guard 2), checks **numeric & citation groundedness** on every answer, and tracks quality via a built-in **RAGAS-style evaluation dashboard**.
- **Zero-cost, portable stack:** Runs locally on CPU with no Docker or paid subscriptions required, and scales cleanly to **Docker Compose**, **Qdrant Cloud**, **PostgreSQL**, and **Redis** via `.env`.

---

## Architecture

```text
PDF / DOCX / TXT / MD / URL
        │
        ▼
  Page-aware Parser (+ optional RapidOCR fallback for scanned PDFs)
        │
        ▼
  Structure-aware Chunker (tracks section headings + exact page numbers)
        │
        ├──► FastEmbed ONNX (BAAI/bge-small-en-v1.5) ──► Qdrant (local disk or Cloud)
        │                                                       │ (RBAC payload filter)
        └──► BM25Okapi Keyword Index ───────────────────────────┤
                                                                ▼
                                                Reciprocal Rank Fusion (RRF)
                                                                │
                                                                ▼
                          Grounded Prompt (+ inline [1] rules + anti-injection)
                                                                │
                                                                ▼
                           Groq (primary) ──fallback──► Gemini API (backup/eval)
                                                                │
                                                                ▼
                      SSE Stream ──► React UI + Citation Drawer + Latency Metrics
```

---

## Why Each Technology Was Chosen

| Layer | Choice | Why |
|---|---|---|
| **LLM** | **Groq** (primary) + **Gemini API** (fallback) | Zero local RAM (ideal for 8 GB laptops), fast streaming, free tiers with no credit card. Automatic fallback handles rate limits. |
| **Embeddings** | **FastEmbed (ONNX)** + `BAAI/bge-small-en-v1.5` | Runs real Hugging Face models ~10× lighter than PyTorch on CPU. |
| **Hybrid Search** | **Qdrant** (dense) + **BM25** (sparse) + **RRF** | Dense vectors capture meaning; BM25 catches exact clause numbers, acronyms, and IDs. RRF fuses rankings without fragile score normalization. |
| **RBAC** | `access_level` metadata filtered **at retrieval time** | Unauthorized chunks are excluded inside Qdrant & BM25 *before* reaching the LLM. |
| **Cache** | TTL Cache (`memory` locally, `REDIS_URL` in prod) | Zero setup in dev; swaps to Upstash Redis free tier via `.env`. |
| **Streaming** | **Server-Sent Events (SSE)** | Simpler than WebSockets for one-way token streaming; emits `meta`, `token`, `done`, `error`. |
| **Database** | **SQLite** locally → **PostgreSQL** later | SQLAlchemy models swap cleanly via `DATABASE_URL`. |

---

## Quick Start (Windows PowerShell)

### 1. Configure `.env` (free API key, no credit card)
```powershell
Copy-Item .env.example .env
```
Open `.env` and add at least one free key:
- **Groq (recommended):** https://console.groq.com/keys → set `GROQ_API_KEY=...`
- **Gemini (backup / eval):** https://aistudio.google.com/apikey → set `GEMINI_API_KEY=...`

*(You can still test document upload and hybrid search without a key — the app runs in **Retrieval Preview** mode!)*

### 2. Start the Backend (FastAPI)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
API docs: http://127.0.0.1:8000/docs

### 3. Start the Frontend (React + Vite)
Open a second terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open http://localhost:5173

---

## Try It Right Away
1. Upload `sample_docs/sample_nda.md` with access level **Associate**.
2. Switch the top-right **Role** dropdown to **Public** and ask *"What is the confidentiality period?"* → RBAC blocks it cleanly!
3. Switch **Role** back to **Associate** and ask the same question → get a streamed answer with clickable `[1]` citations, page numbers, and **Vector / BM25 / RRF** scores.
4. Toggle **Search** between **Hybrid**, **Vector Only**, and **BM25 Only** to compare exact clause lookups (e.g., *"Section 4.2"*) live!

---

## Running Unit Tests
```powershell
cd backend
pytest -v
```

---

## Roadmap
- [x] **Phase 1:** Multi-doc upload (`PDF`/`DOCX`/`TXT`/`MD`/`URL`), optional OCR hook, structure-aware chunking, FastEmbed ONNX, Qdrant + BM25 Hybrid Search (RRF), Groq + Gemini fallback, SSE streaming, citations drawer, TTL cache, RBAC-ready filters, telemetry strip.
- [x] **Phase 2:** Cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2` ONNX), conversational query rewriting, **RAGAS-style evaluation suite & Recharts dashboard** (Vector vs BM25 vs Hybrid vs Hybrid + Rerank).
- [x] **Phase 3:** JWT authentication + server-side RBAC enforcement (4 seeded demo accounts), two-layer prompt-injection guard (`regex` + Groq **`meta-llama/llama-prompt-guard-2-86m`**), groundedness/hallucination verification badges, Docker Compose, and [DEPLOYMENT.md](DEPLOYMENT.md) (\$0 free-tier deploy guide).

## Demo Login Accounts (Phase 3 JWT RBAC)
Click **Sign In (JWT RBAC Demo)** in the sidebar (or use `/api/auth/login`):
- **Admin:** `admin@legalmind.ai` / `admin123`
- **Partner:** `partner@legalmind.ai` / `partner123`
- **Associate:** `associate@legalmind.ai` / `associate123`
- **Guest (Public):** `guest@legalmind.ai` / `guest123`

When signed in, the backend strictly enforces the verified JWT token's role — even if a client tampers with the request body.
