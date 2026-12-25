# Free (\$0, No Credit Card) Cloud Deployment Guide

Instead of AWS (which requires a credit card), you can host **LegalMind AI** live on your resume for **\$0/month** using free tiers that mirror real production architecture:

| Component | Free Provider | What You Get |
|---|---|---|
| **Vector DB** | **Qdrant Cloud** | 1 GB managed cluster free forever |
| **PostgreSQL** | **Neon** (or Supabase) | Free serverless Postgres |
| **Redis Cache** | **Upstash Redis** | Free serverless Redis |
| **Backend API** | **Render** or **Hugging Face Spaces (Docker)** | Free container hosting for FastAPI |
| **Frontend UI** | **Vercel** or **Netlify** | Free React/Vite hosting + HTTPS |
| **LLM + Guard** | **Groq** + **Google AI Studio (Gemini)** | Free API keys, no credit card |

---

## Step-by-Step Deployment

### 1. Provision Free Managed Data Stores
1. **Qdrant Cloud** → create a cluster → copy `QDRANT_URL` and `QDRANT_API_KEY`.
2. **Neon** → create a Postgres project → copy `DATABASE_URL` (`postgresql://...`).
3. **Upstash** → create a Redis database → copy `REDIS_URL` (`rediss://...`).

### 2. Deploy Backend (`FastAPI`)
Push your repo to GitHub (**double-check `.env` is NOT committed!**).
Create a new Web Service on **Render** (Root Directory: `backend`, Runtime: `Docker`) or a **Hugging Face Space** (SDK: `Docker`) and set these environment variables:
- `GROQ_API_KEY`, `GEMINI_API_KEY`
- `GROQ_MODEL=openai/gpt-oss-120b`, `GEMINI_MODEL=gemini-2.5-flash`
- `QDRANT_URL`, `QDRANT_API_KEY`
- `DATABASE_URL` (your Neon URL)
- `REDIS_URL` (your Upstash URL)
- `JWT_SECRET` (generate a long random string!)
- `AUTH_REQUIRED=true` *(optional: enforce login strictly in public demos)*
- `ALLOWED_ORIGINS=https://your-app.vercel.app`

### 3. Deploy Frontend (`React + Vite`)
1. Import the repo into **Vercel** with Root Directory: `frontend`.
2. Set `frontend/vercel.json` to rewrite `/api/*` → `https://your-backend-url/api/*` (or set up a Vite/env API base URL).
3. Deploy — share your live `https://your-app.vercel.app` link on your resume, LinkedIn, and GitHub README!

### 4. Local Docker Full Stack (Optional)
If you later install Docker Desktop (free for personal use):
```powershell
docker compose up --build
```
Open `http://localhost:3000` — runs **Qdrant + Postgres + Redis + FastAPI + React/Nginx** together in one command!
