from __future__ import annotations

import os
import sys
from pathlib import Path

# Add `backend/` to sys.path so pytest works cleanly from any directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("EMBEDDING_OFFLINE_MOCK", "true")

from app.services.bm25_index import BM25Entry, BM25Index, tokenize
from app.services.cache import TTLCache
from app.services.chunker import chunk_pages
from app.services.parsers import ParsedPage
from app.services.rag_pipeline import build_citations, build_messages
from app.services.retrieval import reciprocal_rank_fusion
from app.services.vector_store import VectorHit


def test_structure_aware_chunker_tracks_sections_and_pages():
    pages = [
        ParsedPage(
            page_number=1,
            text=(
                "## 1. Confidentiality\n\n"
                "Receiving Party shall hold all Confidential Information in strict confidence. "
                * 12
                + "\n\n## 2. Termination\n\n"
                "Either party may terminate this Agreement with 30 days written notice."
            ),
        ),
        ParsedPage(
            page_number=2,
            text="All payment obligations survive termination of this Agreement.",
        ),
    ]
    chunks = chunk_pages(pages, chunk_size_chars=400, overlap_chars=60)
    assert len(chunks) >= 3
    assert chunks[0].page_number == 1
    assert "Confidentiality" in chunks[0].section_title
    assert chunks[-1].page_number == 2
    assert all(c.text.strip() for c in chunks)


def test_bm25_respects_rbac_role_filtering():
    index = BM25Index()
    entries = [
        BM25Entry(
            chunk_id="c1",
            document_id="d1",
            access_level="public",
            filename="handbook.pdf",
            page_number=1,
            section_title="Leave Policy",
            text="Employees receive 20 days of annual paid leave.",
            tokens=tokenize("Leave Policy Employees receive 20 days of annual paid leave."),
        ),
        BM25Entry(
            chunk_id="c2",
            document_id="d2",
            access_level="partner",
            filename="partner_bonus.pdf",
            page_number=1,
            section_title="Bonus",
            text="Partner annual bonus pool is 15 percent of revenue.",
            tokens=tokenize("Bonus Partner annual bonus pool is 15 percent of revenue."),
        ),
    ]
    index.rebuild(entries)

    # Partner-only terms must NEVER leak to public role
    public_hits = index.search("bonus revenue", allowed_access_levels=["public"])
    assert public_hits == []

    # Partner role sees the confidential bonus chunk ranked #1 even with shared term "annual"
    partner_hits = index.search("annual bonus revenue", allowed_access_levels=["public", "associate", "partner"])
    assert len(partner_hits) >= 1
    assert partner_hits[0].chunk_id == "c2"


def test_reciprocal_rank_fusion_boosts_consensus_hits():
    v_hits = [
        VectorHit(
            chunk_id="only_vec",
            score=0.91,
            payload={"document_id": "d1", "filename": "a.pdf", "page_number": 1, "section_title": "", "access_level": "public", "text": "vec"},
        ),
        VectorHit(
            chunk_id="both",
            score=0.85,
            payload={"document_id": "d1", "filename": "a.pdf", "page_number": 2, "section_title": "Sec 2", "access_level": "public", "text": "both"},
        ),
    ]
    b_hits = [
        type(
            "Hit",
            (),
            {
                "chunk_id": "both",
                "score": 8.2,
                "entry": BM25Entry("both", "d1", "public", "a.pdf", 2, "Sec 2", "both", ["both"]),
            },
        )(),
        type(
            "Hit",
            (),
            {
                "chunk_id": "only_bm25",
                "score": 4.1,
                "entry": BM25Entry("only_bm25", "d2", "public", "b.pdf", 1, "", "bm25", ["bm25"]),
            },
        )(),
    ]

    fused = reciprocal_rank_fusion(v_hits, b_hits, rrf_k=60, top_k=3)
    assert fused[0].chunk_id == "both"
    assert fused[0].vector_score == 0.85
    assert fused[0].bm25_score == 8.2
    assert len(fused) == 3


def test_ttl_cache_roundtrip_and_clear():
    cache = TTLCache(ttl_seconds=60, max_items=2)
    key = TTLCache.make_key("rag", {"query": "termination notice", "role": "public"})
    assert cache.get(key) is None
    cache.set(key, {"answer": "30 days [1]"})
    assert cache.get(key) == {"answer": "30 days [1]"}
    cache.clear()
    assert cache.get(key) is None


def test_prompt_builder_includes_citations_and_grounding_rules():
    v_hits = [
        VectorHit(
            chunk_id="c1",
            score=0.88,
            payload={
                "document_id": "d1",
                "filename": "NDA.pdf",
                "page_number": 3,
                "section_title": "4.1 Term",
                "access_level": "associate",
                "text": "This NDA remains in effect for three years.",
            },
        )
    ]
    fused = reciprocal_rank_fusion(v_hits, [], top_k=3)
    citations = build_citations(fused)
    assert citations[0].index == 1
    assert citations[0].filename == "NDA.pdf"
    assert citations[0].page_number == 3

    messages = build_messages("How long does the NDA last?", fused, history=[])
    assert messages[0]["role"] == "system"
    assert "ONLY" in messages[0]["content"]
    assert "[1] Document: NDA.pdf | Page: 3" in messages[-1]["content"]
