from __future__ import annotations

import logging
import re
from typing import List

from app.services.llm_client import LLMClient, LLMNotConfiguredError

logger = logging.getLogger(__name__)

_REWRITE_SYSTEM = (
    "You rewrite follow-up questions into standalone search queries for document retrieval. "
    "Use the conversation history to resolve pronouns (it, they, that, its, this clause). "
    "Return ONLY the rewritten search query — no quotes, no explanation, max 25 words. "
    "If the question is already standalone, return it unchanged."
)

# Skip LLM rewrite call when the message clearly doesn't reference prior turns
_PRONOUN_OR_FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|their|that|this|those|these|same|above|previous|former|latter|also|more|else|and what|what about)\b",
    re.IGNORECASE,
)


def needs_rewrite(query: str, history: List[dict[str, str]]) -> bool:
    if not history:
        return False
    words = query.strip().split()
    if len(words) <= 6:
        return True
    return bool(_PRONOUN_OR_FOLLOWUP_RE.search(query))


def rewrite_query(
    query: str,
    history: List[dict[str, str]],
    llm_client: LLMClient | None = None,
) -> tuple[str, bool]:
    """Condense a conversational follow-up into a standalone retrieval query.

    Why?
    - If turn 1 asked about "sample_nda.md" and turn 2 asks "What about its liability cap?",
      raw vector search doesn't know what "its" refers to.
    - Query rewriting turns it into "What is the liability cap in the Mutual NDA?".
    - Returns (effective_query, was_rewritten).
    """
    if not needs_rewrite(query, history):
        return query, False

    recent = []
    for m in history[-4:]:
        role = "User" if m.get("role") == "user" else "Assistant"
        content = (m.get("content") or "")[:300].replace("\n", " ")
        if content:
            recent.append(f"{role}: {content}")

    if not recent:
        return query, False

    messages = [
        {"role": "system", "content": _REWRITE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"CONVERSATION:\n{chr(10).join(recent)}\n\n"
                f"FOLLOW-UP QUESTION: {query}\n\n"
                "STANDALONE QUERY:"
            ),
        },
    ]

    try:
        client = llm_client or LLMClient()
        _provider, _model, token_iter = client.stream_chat(messages, temperature=0.0)
        rewritten = "".join(token_iter).strip().strip('"').strip("'")
        # Guard against empty or rambling outputs
        if not rewritten or len(rewritten) > 260 or "\n" in rewritten:
            return query, False
        changed = rewritten.lower() != query.strip().lower()
        return rewritten, changed
    except LLMNotConfiguredError:
        return query, False
    except Exception as exc:
        logger.warning("Query rewrite failed, using original query: %s", exc)
        return query, False
