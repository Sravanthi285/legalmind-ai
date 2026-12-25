from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Configure isolated temp storage BEFORE importing app modules
_TMP = tempfile.mkdtemp(prefix="legalmind_api_test_")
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


def test_upload_rbac_hybrid_stream_and_delete_lifecycle():
    sample_path = PROJECT_ROOT / "sample_docs" / "sample_nda.md"
    sample_bytes = sample_path.read_bytes()

    with TestClient(app) as client:
        # 1. Health check
        health = client.get("/api/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["qdrant_mode"] == "local"

        # 2. Upload sample NDA restricted to "associate" role
        upload = client.post(
            "/api/documents/upload",
            files=[("files", ("sample_nda.md", sample_bytes, "text/markdown"))],
            data={"access_level": "associate"},
        )
        assert upload.status_code == 200, upload.text
        doc = upload.json()[0]
        assert doc["chunk_count"] >= 1
        assert doc["access_level"] == "associate"

        # 3. RBAC enforcement: "public" user MUST NOT see associate chunks
        pub_resp = client.post(
            "/api/chat/stream",
            json={
                "query": "What is the survival period in Section 4.2?",
                "user_role": "public",
                "search_mode": "hybrid",
            },
        )
        assert pub_resp.status_code == 200
        assert "no-context-refusal" in pub_resp.text
        assert "three (3) years" not in pub_resp.text

        # 4. Authorized "associate" user retrieves exact cited NDA clause via hybrid search
        assoc_resp = client.post(
            "/api/chat/stream",
            json={
                "query": "What is the survival period in Section 4.2?",
                "user_role": "associate",
                "search_mode": "hybrid",
            },
        )
        assert assoc_resp.status_code == 200
        assert "event: meta" in assoc_resp.text
        assert "event: token" in assoc_resp.text
        assert "event: done" in assoc_resp.text
        assert "sample_nda.md" in assoc_resp.text
        assert '"cache_hit": false' in assoc_resp.text

        # 5. Deleting the document cleans up SQLite + Qdrant vectors + BM25 index
        deleted = client.delete(f"/api/documents/{doc['id']}")
        assert deleted.status_code == 200

        h_after = client.get("/api/health").json()
        assert h_after["document_count"] == 0
        assert h_after["vector_count"] == 0
