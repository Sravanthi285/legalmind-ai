from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from app.services.parsers import ParsedPage


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    section_title: str
    text: str


# Matches common legal & markdown headings (e.g., "## Term", "ARTICLE IV", "3.2 Termination")
_HEADING_RE = re.compile(
    r"^(#{1,4}\s+.+|(?:ARTICLE|SECTION|CLAUSE)\s+[IVX\d]+.*|\d+(?:\.\d+)*\s+[A-Z][^\n]{2,80})$"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    return bool(_HEADING_RE.match(stripped))


def _split_long_paragraph(paragraph: str, max_chars: int) -> List[str]:
    """Split an oversized paragraph on sentence boundaries (hard-slice as last resort)."""
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = _SENTENCE_SPLIT_RE.split(paragraph)
    pieces: List[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(sent), max_chars):
                pieces.append(sent[start : start + max_chars].strip())
        elif len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip() if current else sent
        else:
            pieces.append(current)
            current = sent

    if current:
        pieces.append(current)
    return pieces


def _tail_overlap(text: str, overlap_chars: int) -> str:
    """Grab the last ~overlap_chars while snapping to a word boundary."""
    if overlap_chars <= 0 or len(text) <= overlap_chars:
        return text if overlap_chars > 0 else ""
    snippet = text[-overlap_chars:]
    first_space = snippet.find(" ")
    if first_space > 0 and first_space < len(snippet) // 2:
        snippet = snippet[first_space + 1 :]
    return snippet.strip()


def chunk_pages(
    pages: List[ParsedPage],
    chunk_size_chars: int = 1200,
    overlap_chars: int = 200,
) -> List[TextChunk]:
    """Structure-aware chunker designed for legal & enterprise documents.

    Why structure-aware instead of naive fixed-size slicing?
    - Legal clauses lose meaning when sliced mid-sentence.
    - Tracking `section_title` (e.g. "3.2 Termination") and `page_number` dramatically
      improves both BM25 keyword hits and citation quality!
    - Overlap preserves context across chunk boundaries.
    """
    chunks: List[TextChunk] = []
    current_section = ""
    chunk_idx = 0

    for page in pages:
        raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", page.text) if p.strip()]
        units: List[tuple[str, str]] = []  # (section_title, text)

        for para in raw_paragraphs:
            first_line = para.split("\n", 1)[0].strip()
            if _is_heading(first_line):
                current_section = first_line.lstrip("#").strip()[:200]
                remainder = para.split("\n", 1)[1].strip() if "\n" in para else ""
                if remainder:
                    for piece in _split_long_paragraph(remainder, chunk_size_chars):
                        units.append((current_section, piece))
                else:
                    units.append((current_section, first_line.lstrip("#").strip()))
            else:
                for piece in _split_long_paragraph(para, chunk_size_chars):
                    units.append((current_section, piece))

        buffer = ""
        buffer_section = current_section

        for sec, piece in units:
            if not buffer:
                buffer = piece
                buffer_section = sec
                continue

            if len(buffer) + len(piece) + 2 <= chunk_size_chars:
                buffer = f"{buffer}\n\n{piece}"
                if not buffer_section and sec:
                    buffer_section = sec
            else:
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_idx,
                        page_number=page.page_number,
                        section_title=buffer_section,
                        text=buffer.strip(),
                    )
                )
                chunk_idx += 1
                overlap = _tail_overlap(buffer, overlap_chars)
                if overlap and len(overlap) + len(piece) + 2 <= chunk_size_chars:
                    buffer = f"{overlap}\n\n{piece}"
                else:
                    buffer = piece
                buffer_section = sec

        if buffer.strip():
            chunks.append(
                TextChunk(
                    chunk_index=chunk_idx,
                    page_number=page.page_number,
                    section_title=buffer_section,
                    text=buffer.strip(),
                )
            )
            chunk_idx += 1

    return chunks
