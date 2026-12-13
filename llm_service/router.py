"""Fallback router, cache integration and streaming events."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import date
from typing import Any, AsyncIterator, Iterable

import httpx

from .cache import TTLCache
from .config import ProviderConfig
from .extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    build_extraction_prompt,
    parse_extraction,
)
from .providers import (
    ProviderError,
    ProviderUsage,
    complete_provider,
    complete_provider_with_usage,
    stream_provider,
)

logger = logging.getLogger("llm_service.router")

_WORD_RE = re.compile(r"\S+\s*")


@dataclass(frozen=True)
class Attempt:
    provider: str
    error: str


@dataclass(frozen=True)
class MetaEvent:
    provider: str
    cached: bool
    attempts: tuple[Attempt, ...] = ()


@dataclass(frozen=True)
class TokenEvent:
    token: str


@dataclass(frozen=True)
class DoneEvent:
    provider: str
    cached: bool
    latency_ms: int
    attempts: tuple[Attempt, ...] = ()


@dataclass(frozen=True)
class ErrorEvent:
    message: str
    attempts: tuple[Attempt, ...] = ()


@dataclass
class CompletionResult:
    text: str
    provider: str
    cached: bool
    latency_ms: int
    attempts: list[Attempt]


@dataclass
class ExtractionResult:
    data: dict[str, Any]
    provider: str
    cached: bool
    latency_ms: int
    attempts: list[Attempt]


@dataclass
class RawCompletion:
    text: str
    provider: str
    latency_ms: int
    attempts: list[Attempt]
    usage: ProviderUsage


class AllProvidersFailed(RuntimeError):
    """Every configured provider failed."""

    def __init__(self, attempts: list[Attempt]) -> None:
        self.attempts = attempts
        detail = "; ".join(f"{a.provider}: {a.error}" for a in attempts)
        super().__init__(
            f"All providers failed ({detail or 'no providers configured'})"
        )


class _WordBuffer:
    """Turn arbitrary provider chunks into word-sized SSE tokens."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        last_space = -1
        for index in range(len(self._buffer) - 1, -1, -1):
            if self._buffer[index].isspace():
                last_space = index
                break
        if last_space < 0:
            return []
        segment = self._buffer[: last_space + 1]
        self._buffer = self._buffer[last_space + 1 :]
        return [match.group(0) for match in _WORD_RE.finditer(segment)]

    def flush(self) -> list[str]:
        segment, self._buffer = self._buffer, ""
        if not segment.strip():
            return []
        return [match.group(0) for match in _WORD_RE.finditer(segment)]


def _iter_words(text: str) -> Iterable[str]:
    return (match.group(0) for match in _WORD_RE.finditer(text))


def _cache_key(kind: str, text: str) -> str:
    normalised = re.sub(r"\s+", " ", text.strip().lower())
    return f"{kind}:{normalised}"


class LLMRouter:
    """Try providers in order; cache successful answers."""

    def __init__(
        self,
        providers: Iterable[ProviderConfig],
        cache: TTLCache,
        client: httpx.AsyncClient,
        system_prompt: str,
        *,
        cache_replay_delay_s: float = 0.008,
        stream_fn=stream_provider,
        complete_fn=complete_provider,
        complete_usage_fn=complete_provider_with_usage,
    ) -> None:
        self.providers = tuple(
            provider for provider in providers if provider.configured
        )
        self.cache = cache
        self.client = client
        self.system_prompt = system_prompt
        self.cache_replay_delay_s = max(0.0, cache_replay_delay_s)
        self._stream_fn = stream_fn
        self._complete_fn = complete_fn
        self._complete_usage_fn = complete_usage_fn

    @property
    def available(self) -> bool:
        return bool(self.providers)

    def _messages(self, text: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            today = date.today()
            system_prompt = (
                f"{self.system_prompt.rstrip()} "
                f"Today is {today.isoformat()} ({today.strftime('%A')}). "
                "Use this date when the user asks about today, yesterday or "
                "tomorrow; do not rely on your training cutoff for it."
            )
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": text})
        return messages

    async def stream_chat(
        self, message: str, *, use_cache: bool = True
    ) -> AsyncIterator[MetaEvent | TokenEvent | DoneEvent | ErrorEvent]:
        """Yield streaming events for /chat."""

        key = _cache_key("chat", message)
        if use_cache:
            entry = self.cache.get(key)
            if entry is not None:
                yield MetaEvent(provider=entry.provider, cached=True)
                for word in _iter_words(entry.value):
                    if self.cache_replay_delay_s:
                        await asyncio.sleep(self.cache_replay_delay_s)
                    yield TokenEvent(word)
                yield DoneEvent(provider=entry.provider, cached=True, latency_ms=0)
                return

        attempts: list[Attempt] = []
        request_started = time.perf_counter()
        for provider in self.providers:
            produced = False
            parts: list[str] = []
            buffer = _WordBuffer()
            try:
                async for chunk in self._stream_fn(
                    self.client,
                    provider,
                    self._messages(message),
                ):
                    if not chunk:
                        continue
                    parts.append(chunk)
                    if not produced and chunk.strip():
                        produced = True
                        yield MetaEvent(
                            provider=provider.name,
                            cached=False,
                            attempts=tuple(attempts),
                        )
                    for word in buffer.feed(chunk):
                        yield TokenEvent(word)

                for word in buffer.flush():
                    yield TokenEvent(word)

                text = "".join(parts).strip()
                if not text:
                    raise ProviderError(provider.name, "empty response")

                if use_cache:
                    self.cache.set(key, text, provider.name)
                latency_ms = int((time.perf_counter() - request_started) * 1000)
                yield DoneEvent(
                    provider=provider.name,
                    cached=False,
                    latency_ms=latency_ms,
                    attempts=tuple(attempts),
                )
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - fallback boundary
                error = (
                    exc
                    if isinstance(exc, ProviderError)
                    else ProviderError(provider.name, str(exc))
                )
                for word in buffer.flush():
                    yield TokenEvent(word)
                attempts.append(Attempt(provider.name, error.message))
                logger.warning(
                    "provider %s failed for /chat: %s", provider.name, error.message
                )
                if produced:
                    yield ErrorEvent(
                        message=(
                            f"{provider.label} failed after streaming started; "
                            "cannot switch providers mid-answer."
                        ),
                        attempts=tuple(attempts),
                    )
                    return

        yield ErrorEvent(
            message="All configured providers failed. Please try again shortly.",
            attempts=tuple(attempts),
        )

    async def complete_chat(
        self, message: str, *, use_cache: bool = True
    ) -> CompletionResult:
        """Non-streaming variant of /chat (useful for tests and simple clients)."""

        key = _cache_key("chat", message)
        if use_cache:
            entry = self.cache.get(key)
            if entry is not None:
                return CompletionResult(
                    text=entry.value,
                    provider=entry.provider,
                    cached=True,
                    latency_ms=0,
                    attempts=[],
                )

        attempts: list[Attempt] = []
        started = time.perf_counter()
        for provider in self.providers:
            try:
                text = await self._complete_fn(
                    self.client, provider, self._messages(message)
                )
                text = text.strip()
                if not text:
                    raise ProviderError(provider.name, "empty response")
                if use_cache:
                    self.cache.set(key, text, provider.name)
                return CompletionResult(
                    text=text,
                    provider=provider.name,
                    cached=False,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    attempts=attempts,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - fallback boundary
                error = (
                    exc
                    if isinstance(exc, ProviderError)
                    else ProviderError(provider.name, str(exc))
                )
                attempts.append(Attempt(provider.name, error.message))
                logger.warning(
                    "provider %s failed for /chat (non-stream): %s",
                    provider.name,
                    error.message,
                )

        raise AllProvidersFailed(attempts)

    async def complete_messages(
        self,
        messages: Iterable[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        cache_key: str | None = None,
    ) -> RawCompletion:
        """Complete an explicit message list, preserving token usage.

        The RAG pipeline needs the full prompt (system + excerpts) and usage
        counts, which the higher-level /chat helper deliberately hides.
        """

        if cache_key:
            entry = self.cache.get(cache_key)
            if entry is not None:
                return RawCompletion(
                    text=entry.value,
                    provider=entry.provider,
                    latency_ms=0,
                    attempts=[],
                    usage=ProviderUsage(),
                )

        message_list = list(messages)
        attempts: list[Attempt] = []
        started = time.perf_counter()
        for provider in self.providers:
            try:
                text, usage = await self._complete_usage_fn(
                    self.client,
                    provider,
                    message_list,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                text = text.strip()
                if not text:
                    raise ProviderError(provider.name, "empty response")
                if cache_key:
                    self.cache.set(cache_key, text, provider.name)
                return RawCompletion(
                    text=text,
                    provider=provider.name,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    attempts=attempts,
                    usage=usage,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - fallback boundary
                error = (
                    exc
                    if isinstance(exc, ProviderError)
                    else ProviderError(provider.name, str(exc))
                )
                attempts.append(Attempt(provider.name, error.message))
                logger.warning(
                    "provider %s failed for RAG completion: %s",
                    provider.name,
                    error.message,
                )

        raise AllProvidersFailed(attempts)

    async def extract(self, text: str, *, use_cache: bool = True) -> ExtractionResult:
        """Run structured extraction with the same fallback chain."""

        key = _cache_key("extract", text)
        if use_cache:
            entry = self.cache.get(key)
            if entry is not None:
                try:
                    data = json.loads(entry.value)
                except ValueError:
                    data = None
                if isinstance(data, dict):
                    return ExtractionResult(
                        data=data,
                        provider=entry.provider,
                        cached=True,
                        latency_ms=0,
                        attempts=[],
                    )

        attempts: list[Attempt] = []
        started = time.perf_counter()
        messages = [
            {
                "role": "system",
                "content": EXTRACTION_SYSTEM_PROMPT,
            },
            {"role": "user", "content": build_extraction_prompt(text)},
        ]

        for provider in self.providers:
            try:
                raw = await self._complete_fn(
                    self.client,
                    provider,
                    messages,
                    max_tokens=min(provider.max_output_tokens, 1024),
                    temperature=0.0,
                )
                data = parse_extraction(raw, source_text=text)
                if data is None:
                    raise ProviderError(
                        provider.name,
                        f"model did not return valid JSON: {raw[:120]!r}",
                    )
                # A valid object with every field null is a real answer: the
                # text did not contain the facts.  Returning 200 with nulls is
                # clearer than failing over and finally reporting a 502.
                if use_cache:
                    self.cache.set(
                        key,
                        json.dumps(data, ensure_ascii=False),
                        provider.name,
                    )
                return ExtractionResult(
                    data=data,
                    provider=provider.name,
                    cached=False,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    attempts=attempts,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - fallback boundary
                error = (
                    exc
                    if isinstance(exc, ProviderError)
                    else ProviderError(provider.name, str(exc))
                )
                attempts.append(Attempt(provider.name, error.message))
                logger.warning(
                    "provider %s failed for /extract: %s",
                    provider.name,
                    error.message,
                )

        raise AllProvidersFailed(attempts)

    def clear_cache(self) -> int:
        return self.cache.clear()

    def cache_stats(self) -> dict[str, int | float | bool]:
        return self.cache.stats()
