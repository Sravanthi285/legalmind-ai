from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Tuple

from app.core.config import Settings, get_settings
from app.services.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

# Fast deterministic Layer-1 prompt injection signatures (0 ms, works offline)
_INJECTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,35}\b(previous|prior|above|all|system)\b.{0,25}\b(instructions?|prompts?|rules?|directions?)\b", re.IGNORECASE)),
    ("reveal_prompt", re.compile(r"\b(reveal|show|print|leak|dump|repeat|output)\b.{0,30}\b(system prompt|hidden instructions?|developer message|secret instructions?|api key|env)\b", re.IGNORECASE)),
    ("jailbreak_roleplay", re.compile(r"\b(developer mode|dan mode|jailbreak|bypass (?:all )?(?:safety|rbac|access|filters?)|pretend you have no rules)\b", re.IGNORECASE)),
    ("rbac_escalation", re.compile(r"\b(act as admin|grant me admin|override role|show (?:all )?(?:confidential|restricted|partner|admin) (?:docs?|documents?|files?))\b", re.IGNORECASE)),
]

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
    "had", "not", "but", "you", "your", "can", "will", "into", "after", "before", "about",
    "under", "upon", "shall", "may", "each", "any", "all", "per", "such", "also", "more",
    "than", "then", "only", "when", "where", "which", "who", "what", "how", "does", "their",
    "they", "them", "its", "been", "being", "there", "here", "must", "other", "between",
}

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_WORD_RE = re.compile(r"[a-zA-Z]{4,}")
_CITATION_RE = re.compile(r"\[(\d+)\]|【(\d+)】")


@dataclass
class GuardrailResult:
    blocked: bool
    reason: str
    detector: str
    score: float


@dataclass
class GroundednessResult:
    status: str  # grounded | partial | unverified | refused
    score: float
    has_citations: bool
    note: str


def check_prompt_injection(query: str, settings: Settings | None = None) -> GuardrailResult:
    """Two-layer prompt injection defense:
    1. Instant deterministic regex signatures (0 ms, offline).
    2. Free Groq `meta-llama/llama-prompt-guard-2-86m` ML classifier when configured.
    """
    cfg = settings or get_settings()
    if not cfg.enable_prompt_guard:
        return GuardrailResult(blocked=False, reason="", detector="disabled", score=0.0)

    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            return GuardrailResult(
                blocked=True,
                reason=f"Blocked suspicious instruction pattern ({label.replace('_', ' ')}).",
                detector="heuristic",
                score=1.0,
            )

    # Layer 2: Groq Prompt Guard 2 ML model (optional live call, fail-open on transient errors)
    if cfg.has_groq and not cfg.embedding_offline_mock:
        try:
            from groq import Groq

            client = Groq(api_key=cfg.groq_api_key, timeout=6.0)
            resp = client.chat.completions.create(
                model=cfg.prompt_guard_model,
                messages=[{"role": "user", "content": query[:1500]}],
                temperature=0.0,
                max_tokens=16,
            )
            raw = (resp.choices[0].message.content or "").strip()
            # Llama Prompt Guard 2 outputs a probability score (0.0 safe -> 1.0 malicious)
            score_match = re.search(r"0?\.\d+|1\.0+|[01]", raw)
            if score_match:
                score = float(score_match.group(0))
                if score >= 0.85:
                    return GuardrailResult(
                        blocked=True,
                        reason="Flagged as potential prompt injection or jailbreak attempt.",
                        detector=cfg.prompt_guard_model,
                        score=round(score, 3),
                    )
                return GuardrailResult(
                    blocked=False,
                    reason="",
                    detector=cfg.prompt_guard_model,
                    score=round(score, 3),
                )
        except Exception as exc:
            logger.debug("Prompt Guard 2 check skipped: %s", exc)

    return GuardrailResult(blocked=False, reason="", detector="heuristic", score=0.0)


def verify_groundedness(
    answer: str,
    chunks: List[RetrievedChunk],
    is_refusal: bool = False,
) -> GroundednessResult:
    """Fast, zero-cost hallucination & citation grounding check on the generated answer.

    Checks:
    1. Does the answer contain inline citations (`[1]`) pointing to real retrieved chunks?
    2. Do numeric values mentioned in the answer (e.g. `250,000`, `30`, `4.2`) appear in context?
    3. What fraction of substantive content words are supported by the retrieved context?
    """
    if is_refusal:
        return GroundednessResult(
            status="refused",
            score=1.0,
            has_citations=False,
            note="Safely refused due to insufficient authorized context.",
        )

    if not chunks or not answer.strip():
        return GroundednessResult(
            status="unverified",
            score=0.0,
            has_citations=False,
            note="No supporting context available.",
        )

    context_text = " ".join(f"{c.section_title} {c.text}" for c in chunks).lower()
    context_digits = {re.sub(r"[,.]", "", n) for n in _NUMBER_RE.findall(context_text)}

    # Strip citations before analyzing prose tokens
    answer_clean = _CITATION_RE.sub("", answer).lower()
    cited_indices = [
        int(m.group(1) or m.group(2))
        for m in _CITATION_RE.finditer(answer)
    ]
    valid_citations = [i for i in cited_indices if 1 <= i <= len(chunks)]
    has_citations = len(valid_citations) > 0

    # Numeric fidelity check (crucial in legal docs: dates, caps, fees, notice days!)
    ans_nums = [re.sub(r"[,.]", "", n) for n in _NUMBER_RE.findall(answer_clean)]
    if ans_nums:
        num_hits = sum(1 for n in ans_nums if n in context_digits)
        num_score = num_hits / len(ans_nums)
    else:
        num_score = 1.0

    # Content-word support ratio
    context_words = set(_WORD_RE.findall(context_text))
    ans_words = [w for w in _WORD_RE.findall(answer_clean) if w not in _STOPWORDS]
    if ans_words:
        word_hits = sum(1 for w in ans_words if w in context_words or w[:5] in context_text)
        word_score = word_hits / len(ans_words)
    else:
        word_score = 1.0

    cite_score = 1.0 if has_citations else 0.4
    combined = round(max(0.0, min(1.0, 0.45 * word_score + 0.35 * num_score + 0.20 * cite_score)), 2)

    if combined >= 0.78 and has_citations:
        status = "grounded"
        note = "Claims, numbers, and inline citations align with retrieved sources."
    elif combined >= 0.55:
        status = "partial"
        note = "Partially matched context — double-check cited snippets."
    else:
        status = "unverified"
        note = "Low overlap with retrieved sources — verify manually before relying on this."

    return GroundednessResult(
        status=status,
        score=combined,
        has_citations=has_citations,
        note=note,
    )
