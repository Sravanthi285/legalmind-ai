from __future__ import annotations

import logging
import time
from typing import Iterator, List, Tuple

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMNotConfiguredError(RuntimeError):
    """Raised when neither Groq nor Gemini API key is configured."""


class LLMClient:
    """Unified streaming adapter for Groq (primary) and Gemini (backup/eval).

    Why build a thin adapter instead of calling SDKs inside routes?
    1. Free-tier rate limits happen — automatic fallback keeps demos alive.
    2. Switching models or providers becomes a single `.env` change.
    3. Zero vendor lock-in (interviewers love clean provider abstractions).
    """

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def available_providers(self) -> List[str]:
        providers: List[str] = []
        if self.settings.has_groq:
            providers.append("groq")
        if self.settings.has_gemini:
            providers.append("gemini")
        return providers

    def _ordered_providers(self) -> List[str]:
        order: List[str] = []
        for candidate in (self.settings.llm_provider, self.settings.llm_fallback_provider):
            name = (candidate or "").strip().lower()
            if name and name not in order:
                if name == "groq" and self.settings.has_groq:
                    order.append(name)
                elif name == "gemini" and self.settings.has_gemini:
                    order.append(name)
        return order

    def _model_for(self, provider: str) -> str:
        if provider == "groq":
            return self.settings.groq_model
        return self.settings.gemini_model

    def _stream_groq(self, messages: List[dict[str, str]], model: str, temperature: float) -> Iterator[str]:
        from groq import Groq

        client = Groq(api_key=self.settings.groq_api_key)
        stream = client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=1024,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    def _stream_gemini(self, messages: List[dict[str, str]], model: str, temperature: float) -> Iterator[str]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key)

        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        system_instruction = "\n\n".join(system_parts) if system_parts else None

        contents = []
        for m in messages:
            if m["role"] == "system":
                continue
            role = "model" if m["role"] == "assistant" else "user"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=1024,
        )

        for chunk in client.models.generate_content_stream(
            model=model,
            contents=contents,
            config=config,
        ):
            text = getattr(chunk, "text", None)
            if text:
                yield text

    def stream_chat(
        self,
        messages: List[dict[str, str]],
        temperature: float = 0.15,
    ) -> Tuple[str, str, Iterator[str]]:
        """Return (provider, model, token_iterator) with retry + provider fallback."""
        providers = self._ordered_providers()
        if not providers:
            raise LLMNotConfiguredError(
                "No LLM API key configured. Add a free GROQ_API_KEY or GEMINI_API_KEY in .env."
            )

        last_err: Exception | None = None
        for provider in providers:
            model = self._model_for(provider)
            for attempt in range(2):
                try:
                    raw_iter = (
                        self._stream_groq(messages, model, temperature)
                        if provider == "groq"
                        else self._stream_gemini(messages, model, temperature)
                    )
                    # Eagerly pull the first token so rate-limit/auth errors trigger fallback
                    # *before* we commit to streaming a broken response to the user!
                    first_token = next(raw_iter, "")

                    def _chained(first: str, rest: Iterator[str]) -> Iterator[str]:
                        if first:
                            yield first
                        for tok in rest:
                            yield tok

                    return provider, model, _chained(first_token, raw_iter)
                except StopIteration:
                    return provider, model, iter(())
                except Exception as exc:
                    last_err = exc
                    logger.warning(
                        "LLM %s (%s) attempt %d failed: %s",
                        provider,
                        model,
                        attempt + 1,
                        exc,
                    )
                    if attempt == 0:
                        time.sleep(0.5)

        raise RuntimeError(f"All configured LLM providers failed. Last error: {last_err}")
