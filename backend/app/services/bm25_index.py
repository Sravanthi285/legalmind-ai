from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional

from rank_bm25 import BM25Okapi

# Small stopword list to keep keyword matching crisp on legal queries
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were", "will",
    "with", "what", "when", "where", "which", "who", "how", "can", "does", "do",
}
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> List[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1]


@dataclass
class BM25Entry:
    chunk_id: str
    document_id: str
    access_level: str
    filename: str
    page_number: int
    section_title: str
    text: str
    tokens: List[str]


@dataclass
class BM25Hit:
    chunk_id: str
    score: float
    entry: BM25Entry


class BM25Index:
    """In-memory BM25 keyword index backed by SQLite/Postgres chunks.

    Why BM25 alongside vector search?
    - Dense embeddings capture *meaning*, but can miss exact identifiers like
      clause numbers ("Section 14.2"), case IDs, acronyms ("NDA", "GDPR"), or dollar figures.
    - BM25 excels at exact lexical matches. Combining both gives best-of-both-worlds recall!
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._entries: List[BM25Entry] = []
        self._bm25: Optional[BM25Okapi] = None

    def rebuild(self, entries: List[BM25Entry]) -> None:
        with self._lock:
            self._entries = entries
            if entries:
                bm25 = BM25Okapi([e.tokens for e in entries])
                # Standard BM25Okapi IDF becomes <= 0 when a corpus is tiny (e.g. 1-2 uploaded docs)
                # or a term appears in >= half the chunks. Apply Lucene's positive smoothed IDF:
                #   idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
                # Non-matching chunks still score 0.0, while matching terms always stay positive.
                n_docs = len(entries)
                doc_freq: Counter[str] = Counter()
                for entry in entries:
                    doc_freq.update(set(entry.tokens))
                for term, df in doc_freq.items():
                    bm25.idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                self._bm25 = bm25
            else:
                self._bm25 = None

    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    def search(
        self,
        query: str,
        top_k: int = 15,
        allowed_access_levels: Optional[List[str]] = None,
        document_ids: Optional[List[str]] = None,
    ) -> List[BM25Hit]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        with self._lock:
            if not self._bm25 or not self._entries:
                return []
            scores = self._bm25.get_scores(q_tokens)
            allowed_roles = set(allowed_access_levels) if allowed_access_levels is not None else None
            allowed_docs = set(document_ids) if document_ids else None

            ranked: List[BM25Hit] = []
            for entry, score in zip(self._entries, scores):
                if score <= 0:
                    continue
                if allowed_roles is not None and entry.access_level not in allowed_roles:
                    continue
                if allowed_docs is not None and entry.document_id not in allowed_docs:
                    continue
                ranked.append(BM25Hit(chunk_id=entry.chunk_id, score=float(score), entry=entry))

            ranked.sort(key=lambda h: h.score, reverse=True)
            return ranked[:top_k]


_bm25_index = BM25Index()


def get_bm25_index() -> BM25Index:
    return _bm25_index


def sync_bm25_from_db(db) -> int:
    """Reload BM25 index from DB chunks so restarts keep keyword search intact."""
    from app.models.db_models import Chunk, Document

    rows = (
        db.query(Chunk, Document.filename)
        .join(Document, Chunk.document_id == Document.id)
        .filter(Document.status == "ready")
        .all()
    )
    entries = [
        BM25Entry(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            access_level=chunk.access_level,
            filename=filename,
            page_number=chunk.page_number,
            section_title=chunk.section_title,
            text=chunk.text,
            tokens=tokenize(f"{chunk.section_title} {chunk.text}"),
        )
        for chunk, filename in rows
    ]
    _bm25_index.rebuild(entries)
    return len(entries)
