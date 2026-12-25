from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Check once whether RapidOCR is installed (pure pip install, zero system setup)
try:
    from rapidocr_onnxruntime import RapidOCR  # type: ignore

    _OCR_AVAILABLE = True
except Exception:
    RapidOCR = None  # type: ignore
    _OCR_AVAILABLE = False

_ocr_engine = None


def is_ocr_available() -> bool:
    return _OCR_AVAILABLE


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None and _OCR_AVAILABLE:
        _ocr_engine = RapidOCR()
    return _ocr_engine


@dataclass
class ParsedPage:
    page_number: int
    text: str


@dataclass
class ParsedDocument:
    pages: List[ParsedPage]
    source_type: str
    ocr_used: bool = False


def _clean_text(text: str) -> str:
    # Normalize line endings and collapse excessive blank lines while keeping paragraph breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(file_path: Path, enable_ocr: bool = True) -> ParsedDocument:
    """Extract text page-by-page with PyMuPDF; fall back to RapidOCR on scanned pages.

    Why page-by-page?
    - Accurate legal citations require exact page numbers (e.g. "MSA_2025.pdf, p. 4").
    - Running OCR only on pages with almost no selectable text keeps ingestion fast
      on an 8 GB RAM CPU laptop!
    """
    import fitz  # PyMuPDF

    pages: List[ParsedPage] = []
    ocr_used = False

    with fitz.open(str(file_path)) as pdf:
        for idx, page in enumerate(pdf, start=1):
            text = _clean_text(page.get_text("text"))

            if len(text) < 40 and enable_ocr and _OCR_AVAILABLE:
                try:
                    pix = page.get_pixmap(dpi=150)
                    img_bytes = pix.tobytes("png")
                    engine = _get_ocr_engine()
                    result, _ = engine(img_bytes)
                    if result:
                        ocr_text = _clean_text("\n".join(item[1] for item in result if len(item) > 1))
                        if ocr_text:
                            text = ocr_text
                            ocr_used = True
                except Exception as exc:
                    logger.warning("OCR failed on page %d of %s: %s", idx, file_path.name, exc)

            if text:
                pages.append(ParsedPage(page_number=idx, text=text))

    return ParsedDocument(pages=pages, source_type="pdf", ocr_used=ocr_used)


def parse_docx(file_path: Path) -> ParsedDocument:
    """Extract paragraphs & tables from DOCX while preserving headings."""
    from docx import Document as DocxDocument

    doc = DocxDocument(str(file_path))
    blocks: List[str] = []

    for para in doc.paragraphs:
        t = para.text.strip()
        if not t:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name:
            blocks.append(f"\n## {t}")
        else:
            blocks.append(t)

    # Also capture simple table rows (common in contracts/fee schedules!)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                blocks.append(" | ".join(cells))

    full_text = _clean_text("\n\n".join(blocks))
    pages = [ParsedPage(page_number=1, text=full_text)] if full_text else []
    return ParsedDocument(pages=pages, source_type="docx", ocr_used=False)


def parse_plain_text(file_path: Path, source_type: str) -> ParsedDocument:
    text = _clean_text(file_path.read_text(encoding="utf-8", errors="ignore"))
    pages = [ParsedPage(page_number=1, text=text)] if text else []
    return ParsedDocument(pages=pages, source_type=source_type, ocr_used=False)


def parse_file(file_path: Path, enable_ocr: bool = True) -> ParsedDocument:
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(file_path, enable_ocr=enable_ocr)
    if ext == ".docx":
        return parse_docx(file_path)
    if ext == ".md":
        return parse_plain_text(file_path, "md")
    if ext == ".txt":
        return parse_plain_text(file_path, "txt")
    raise ValueError(f"Unsupported file type: {ext}. Supported: .pdf, .docx, .txt, .md")


def parse_url(url: str, timeout_seconds: float = 15.0) -> Tuple[str, ParsedDocument]:
    """Fetch a public webpage and extract clean readable text (basic SSRF guard included)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL must start with http:// or https://")

    hostname = (parsed.hostname or "").lower()
    if hostname in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        raise ValueError("Localhost URLs are blocked for security.")

    headers = {"User-Agent": "LegalMindAI/0.1 (Educational RAG Bot)"}
    with httpx.Client(follow_redirects=True, timeout=timeout_seconds, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
        html = resp.text

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside"]):
        tag.decompose()

    title = (soup.title.string.strip() if soup.title and soup.title.string else parsed.netloc)
    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = _clean_text(main.get_text(separator="\n"))
    pages = [ParsedPage(page_number=1, text=text)] if text else []
    return title, ParsedDocument(pages=pages, source_type="url", ocr_used=False)
