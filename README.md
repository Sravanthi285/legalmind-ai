# LegalMind AI — Enterprise RAG Knowledge Assistant

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5.7-3178C6?logo=typescript&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C)
![Tests](https://img.shields.io/badge/pytest-14%20passing-10B981)

An enterprise **Retrieval-Augmented Generation (RAG)** platform that turns unstructured legal and organizational documents (`PDF`, `DOCX`, `TXT`, `MD`, and web URLs) into fast, verifiable, **source-cited** answers — secured with server-side role-based access control, prompt-injection defense, groundedness verification, and a built-in evaluation dashboard.

---

## Why LegalMind AI Is Efficient & Reliable

| Challenge in Naive RAG | LegalMind AI Approach |
|---|---|
| Vector search misses exact clauses, acronyms, and IDs | **Hybrid Search** combining **BM25** (with Lucene positive smoothed IDF) and **Qdrant dense vectors** via **Reciprocal Rank Fusion (RRF)** |
| Bi-encoder embeddings rank loosely related chunks too high | **Two-stage Cross-Encoder Reranking** (`Xenova/ms-marco-MiniLM-L-6-v2`) jointly scores `(query, passage)` over top-15 candidates |
| PyTorch adds gigabytes of memory and slow CPU cold starts | **ONNX Runtime (`FastEmbed`)** delivers Hugging Face embeddings and reranking at a fraction of the RAM footprint with **sub-25 ms** local retrieval |
| Follow-up questions break retrieval (*"What about its cap?"*) | **Conversational Query Rewriting** resolves pronouns and context before retrieval |
| Hallucinations & silent unauthorized data leakage | **Server-side JWT RBAC** filters chunks *inside* Qdrant and BM25 before generation; **Groundedness Checker** verifies inline citations and numeric fidelity |
| Prompt injection / jailbreaks & LLM rate limits | **Two-layer Prompt Guard** (deterministic rules + Groq `llama-prompt-guard-2-86m`) and **Groq → Gemini** streaming failover with eager first-token probing |

---

## Key Features

- **Multi-format Document Ingestion:** Upload multiple `PDF`, `DOCX`, `TXT`, `MD` files or public web URLs (with basic SSRF protection). Includes page-by-page extraction via PyMuPDF and optional **RapidOCR** fallback for scanned PDFs.
- **Structure-Aware Chunking:** Tracks section headings and exact page numbers while splitting on sentence boundaries with word-aligned overlap for cleaner legal citations.
- **Two-Stage Hybrid Retrieval:** Toggle live between **Hybrid (RRF)**, **Vector Only**, and **BM25 Only**, with optional **ONNX Cross-Encoder Reranking**.
- **Verifiable Citations & Evidence Drawer:** Clickable inline `[1]` badges open a side panel displaying the exact quoted snippet, page number, section title, access role, and **`Rerank / RRF / Vector / BM25`** scores.
- **Real-Time SSE Streaming & Caching:** Streams responses token-by-token over Server-Sent Events with Redis-compatible TTL response caching (automatically invalidated on document upload or deletion).
- **Security & Guardrails:** HS256 JWT authentication, PBKDF2-SHA256 salted password hashing, server-side RBAC enforcement, two-layer prompt-injection defense, and automatic refusal when context is insufficient.
- **RAGAS-Style Evaluation & LLMOps Dashboard:** Interactive **Recharts** dashboard comparing `Vector Only`, `BM25 Only`, `Hybrid (RRF)`, and `Hybrid + Rerank` across *Faithfulness*, *Answer Relevancy*, *Context Precision*, and *Context Recall*, plus live latency, TTFT, and cache-hit telemetry.

---

## Architecture

```text
  PDF / DOCX / TXT / MD / Web URL
                 │
                 ▼
    Page-Aware Parser (+ optional RapidOCR fallback)
                 │
                 ▼
    Structure-Aware Chunker (section headings + page numbers)
                 │
       ┌─────────┴──────────┐
       ▼                    ▼
 FastEmbed (ONNX)      BM25Okapi Index
 BAAI/bge-small-en     (Lucene smoothed IDF)
       │                    │
       ▼                    ▼
    Qdrant DB ──────── RBAC Role Filter ◄── Verified JWT Role
       └─────────┬──────────┘
                 ▼
     Reciprocal Rank Fusion (RRF)
                 │
                 ▼
  Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2, ONNX)
                 │
                 ▼
  Prompt Guard (Regex + Groq Prompt Guard 2)   [runs pre-retrieval]
                 │
                 ▼
  LLM Adapter: Groq (primary) ──fallback──► Gemini API (backup / judge)
                 │
                 ▼
  Groundedness & Citation Verifier (numeric + citation + overlap checks)
                 │
                 ▼
  SSE Stream ──► React UI · Citation Drawer · Eval & Telemetry Dashboard
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Backend & API** | Python 3.13, FastAPI, Uvicorn, Pydantic v2, Pydantic Settings, SQLAlchemy 2, SSE |
| **AI & RAG Pipeline** | Groq API (`openai/gpt-oss-120b`), Google Gemini API (`gemini-2.5-flash`), FastEmbed (ONNX Runtime), `BAAI/bge-small-en-v1.5`, `Xenova/ms-marco-MiniLM-L-6-v2`, `rank-bm25`, Reciprocal Rank Fusion (RRF) |
| **Document Parsing & OCR** | PyMuPDF (`pymupdf`), `python-docx`, BeautifulSoup4, HTTPX, RapidOCR *(optional)* |
| **Vector DB & Storage** | Qdrant (`local` disk mode or Qdrant Cloud), SQLite *(dev)* / PostgreSQL *(Docker / Neon)*, In-memory TTL Cache *(dev)* / Redis *(Docker / Upstash)* |
| **Security & Guardrails** | HS256 JWT (`hmac`/`sha256`), PBKDF2-SHA256 password hashing, Server-side RBAC, Groq `meta-llama/llama-prompt-guard-2-86m` |
| **Evaluation & Testing** | RAGAS-style LLM-as-judge evaluation suite (Gemini preferred), `pytest`, `pytest-asyncio` |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide Icons |
| **DevOps & Deployment** | Docker, Docker Compose, Nginx, GitHub, Vercel / Render / Hugging Face Spaces |

---

## Project Structure

```text
├── backend/
│   ├── app/
│   │   ├── api/              # auth, chat (SSE), documents, eval & analytics, health
│   │   ├── core/             # config (Pydantic Settings), database, JWT/password security
│   │   ├── models/           # SQLAlchemy ORM models (Document, Chunk, Session, EvalRun, User)
│   │   ├── schemas/          # Request/response Pydantic schemas
│   │   ├── services/         # parsers, chunker, embeddings, vector_store, bm25_index,
│   │   │                     # retrieval (RRF), reranker, query_rewriter, guardrails,
│   │   │                     # llm_client, cache, evaluator, rag_pipeline
│   │   └── main.py           # FastAPI app, CORS, truststore SSL, startup lifespan
│   ├── eval_datasets/        # Starter golden Q&A dataset for ablation benchmarks
│   ├── tests/                # Unit & end-to-end API/RBAC/guardrail tests (14 tests)
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/       # Sidebar, ChatArea, CitationDrawer, EvalDashboard, LoginModal
│   │   ├── api.ts            # Typed fetch + SSE client with JWT Bearer auth
│   │   ├── types.ts
│   │   └── App.tsx
│   ├── Dockerfile
│   └── nginx.conf
├── sample_docs/              # Synthetic sample NDA for quick testing
├── docker-compose.yml        # Full stack: Qdrant + Postgres + Redis + FastAPI + React/Nginx
├── DEPLOYMENT.md             # Free-tier cloud deployment guide
└── .env.example
```

---

## Quick Start

### Option A: Local Development (No Docker Required)

**1. Configure environment variables**
```powershell
Copy-Item .env.example .env
```
Add at least one free API key in `.env`:
- **Groq:** https://console.groq.com/keys → `GROQ_API_KEY=...`
- **Gemini (optional fallback & eval judge):** https://aistudio.google.com/apikey → `GEMINI_API_KEY=...`

**2. Start the backend**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

**3. Start the frontend**
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`

### Option B: Docker Compose (Full Stack)
```bash
docker compose up --build
```
Starts **Qdrant**, **PostgreSQL**, **Redis**, **FastAPI**, and **React/Nginx** on `http://localhost:3000`.

---

## Demo RBAC Accounts

Seeded automatically on startup for testing server-side RBAC:

| Role | Email | Password | Access Scope |
|---|---|---|---|
| **Admin** | `admin@legalmind.ai` | `admin123` | `public`, `associate`, `partner`, `admin` |
| **Partner** | `partner@legalmind.ai` | `partner123` | `public`, `associate`, `partner` |
| **Associate** | `associate@legalmind.ai` | `associate123` | `public`, `associate` |
| **Public (Guest)** | `guest@legalmind.ai` | `guest123` | `public` only |

> When authenticated via JWT, the backend strictly enforces the role signed inside the token and ignores any client-supplied role parameter. Set `AUTH_REQUIRED=true` in `.env` to disable unauthenticated preview access.

---

## Key API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Runtime diagnostics (providers, Qdrant mode, vector/doc counts, OCR status) |
| `POST` | `/api/auth/login` · `/register` | Issue HS256 JWT token & enforce RBAC role |
| `POST` | `/api/documents/upload` | Multi-file upload (`PDF`, `DOCX`, `TXT`, `MD`) with `access_level` tagging |
| `POST` | `/api/documents/url` | Fetch, sanitize, and index a public webpage |
| `GET` / `DELETE` | `/api/documents` · `/{id}` | Role-filtered document listing and full vector/index cleanup |
| `POST` | `/api/chat/stream` | SSE streaming chat with Prompt Guard, query rewriting, hybrid search, reranking, and groundedness verification |
| `POST` | `/api/eval/run` | Run 4-strategy ablation benchmark (`vector`, `bm25`, `hybrid`, `hybrid_rerank`) |
| `GET` | `/api/analytics` | Live telemetry (query count, cache-hit rate, avg retrieval/rerank/TTFT latency) |

---

## Running Tests

```powershell
# Backend unit & end-to-end API tests (14/14 passing)
cd backend
pytest -v

# Frontend TypeScript check & production build
cd frontend
npm run build
```

---

## Security Considerations

- Never commit `.env` or `data/` (excluded via `.gitignore`).
- Replace the default `JWT_SECRET` with a cryptographically random value before public deployment.
- **Role-based filtering runs before generation**, preventing unauthorized documents from entering the LLM context window.
- URL ingestion blocks localhost/loopback addresses against basic SSRF.

---

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for a step-by-step free-tier cloud deployment guide using **Qdrant Cloud**, **Neon (PostgreSQL)**, **Upstash (Redis)**, **Render / Hugging Face Spaces**, and **Vercel**.

---

## Future Improvements

- [ ] Multi-tenant organization workspaces & Alembic database migrations
- [ ] API rate limiting and audit logging
- [ ] Async ingestion queue (Celery / ARQ) for very large document batches
- [ ] Larger multi-document evaluation corpus & automated CI benchmark regression checks
