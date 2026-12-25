from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="legalmind_phase2_test_")
os.environ["EMBEDDING_OFFLINE_MOCK"] = "true"
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP}/test.db"
os.environ["QDRANT_PATH"] = f"{_TMP}/qdrant"
os.environ["UPLOAD_DIR"] = f"{_TMP}/uploads"
os.environ["GROQ_API_KEY"] = ""
os.environ["GEMINI_API_KEY"] = ""

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402
from app.services.query_rewriter import needs_rewrite  # noqa: E402
from app.services.rag_pipeline import is_refusal_answer  # noqa: E402
from app.services.reranker import CrossEncoderReranker  # noqa: E402
from app.services.retrieval import RetrievedChunk  # noqa: E402


def test_cross_encoder_reranker_promotes_more_relevant_chunk():
    reranker = CrossEncoderReranker("mock", offline_mock=True)
    chunks = [
        RetrievedChunk("c1", "d1", "doc.md", 1, "Intro", "public", "General welcome overview.", 0.8, 0.5, 0.03),
        RetrievedChunk("c2", "d1", "doc.md", 2, "Liability Cap", "public", "Each party liability cap is USD 250000.", 0.6, 0.4, 0.02),
    ]
    out = reranker.rerank("What is the liability cap?", chunks, top_k=2)
    assert out[0].chunk_id == "c2"
    assert out[0].rerank_score is not None
    assert out[0].rerank_score > (out[1].rerank_score or 0.0)


def test_query_rewriter_trigger_rules():
    assert needs_rewrite("What is the NDA term?", history=[]) is False
    assert needs_rewrite("What about its termination notice?", history=[{"role": "user", "content": "Explain the NDA."}]) is True
    assert needs_rewrite("And fees?", history=[{"role": "user", "content": "Tell me about the contract."}]) is True
    assert needs_rewrite("List all governing law jurisdictions mentioned in the Master Services Agreement", history=[{"role": "user", "content": "Hi"}]) is False


def test_refusal_detection():
    assert is_refusal_answer("I could not find sufficient information in the authorized documents to answer this question.") is True
    assert is_refusal_answer("The notice period is 30 days [1].") is False


def test_eval_benchmark_and_analytics_api_lifecycle():
    sample_path = PROJECT_ROOT / "sample_docs" / "sample_nda.md"
    with TestClient(app) as client:
        up = client.post(
            "/api/documents/upload",
            files=[("files", ("sample_nda.md", sample_path.read_bytes(), "text/markdown"))],
            data={"access_level": "public"},
        )
        assert up.status_code == 200

        # Run a quick 4-strategy ablation eval using offline heuristic judge
        eval_resp = client.post(
            "/api/eval/run",
            json={
                "name": "CI Test Run",
                "user_role": "admin",
                "strategies": ["vector", "bm25", "hybrid", "hybrid_rerank"],
                "samples": [
                    {
                        "question": "What is the liability cap?",
                        "ground_truth": "Each party aggregate liability shall not exceed USD 250,000.",
                    }
                ],
                "top_k": 2,
            },
        )
        assert eval_resp.status_code == 200, eval_resp.text
        data = eval_resp.json()
        assert len(data["summary"]) == 4
        assert {s["strategy"] for s in data["summary"]} == {"vector", "bm25", "hybrid", "hybrid_rerank"}

        # Ensure reranked chat query logs analytics cleanly
        chat_resp = client.post(
            "/api/chat/stream",
            json={
                "query": "What is the liability cap?",
                "user_role": "public",
                "search_mode": "hybrid",
                "use_reranker": True,
            },
        )
        assert chat_resp.status_code == 200
        assert '"used_reranker": true' in chat_resp.text

        analytics = client.get("/api/analytics")
        assert analytics.status_code == 200
        a_data = analytics.json()
        assert a_data["total_queries"] >= 1
        assert a_data["reranker_usage_rate"] > 0

        # Clean up eval run
        del_resp = client.delete(f"/api/eval/runs/{data['id']}")
        assert del_resp.status_code == 200
