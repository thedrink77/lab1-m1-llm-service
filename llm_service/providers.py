"""Provider adapters for Gemini, Groq and NVIDIA NIM.

Gemini uses its native generateContent / streamGenerateContent REST API.
Groq and NVIDIA NIM both expose an OpenAI-compatible /chat/completions API.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import AsyncIterator, Iterable, Mapping
from urllib.parse import quote

import httpx

from .config import ProviderConfig

ChatMessage = Mapping[str, str]
USER_AGENT = "lab1-llm-service/1.0"


class ProviderError(RuntimeError):
    """A provider call failed in a way the fallback router can handle."""

    def __init__(
        self, provider: str, message: str, status_code: int | None = None
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ProviderUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def _as_messages(messages: Iterable[ChatMessage]) -> list[dict[str, str]]:
    normalised: list[dict[str, str]] = []
    for message in messages:
        role = str(message.get("role", "user")).strip().lower()
        content = str(message.get("content", ""))
        if role not in {"system", "user", "assistant"}:
            role = "user"
        if not content:
            continue
        if normalised and normalised[-1]["role"] == role:
            normalised[-1]["content"] += "\n\n" + content
        else:
            normalised.append({"role": role, "content": content})
    return normalised


def _gemini_body(
    provider: ProviderConfig,
    messages: Iterable[ChatMessage],
    *,
    max_tokens: int | None,
    temperature: float | None,
) -> dict[str, object]:
    normalised = _as_messages(messages)
    systems = [m["content"] for m in normalised if m["role"] == "system"]
    contents: list[dict[str, object]] = []
    for message in normalised:
        if message["role"] == "system":
            continue
        role = "model" if message["role"] == "assistant" else "user"
        if contents and contents[-1]["role"] == role:
            parts = contents[-1]["parts"]
            assert isinstance(parts, list)
            parts[0]["text"] += "\n\n" + message["content"]  # type: ignore[index]
        else:
            contents.append({"role": role, "parts": [{"text": message["content"]}]})

    body: dict[str, object] = {
        "contents": contents,
        "generationConfig": {
            "temperature": provider.temperature if temperature is None else temperature,
            "maxOutputTokens": max_tokens or provider.max_output_tokens,
            "topP": provider.top_p,
        },
    }
    if systems:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(systems)}]}
    return body


def _openai_body(
    provider: ProviderConfig,
    messages: Iterable[ChatMessage],
    *,
    stream: bool,
    max_tokens: int | None,
    temperature: float | None,
) -> dict[str, object]:
    body: dict[str, object] = {
        "model": provider.model,
        "messages": _as_messages(messages),
        "temperature": provider.temperature if temperature is None else temperature,
        "max_tokens": max_tokens or provider.max_output_tokens,
        "top_p": provider.top_p,
        "stream": stream,
    }
    # Groq's gpt-oss models expose a separate reasoning stream.  "low" keeps
    # latency and token use down while still leaving room for the answer.
    if provider.name == "groq" and provider.reasoning_effort:
        body["reasoning_effort"] = provider.reasoning_effort
    if provider.extra_body:
        body.update(provider.extra_body)
    return body


_SECRET_SCRUB_RE = re.compile(
    r"(?i)([?&](?:key|api_key|token)=|bearer\s+)[^\s&]+"
)


def sanitize_error_text(raw: str, *, max_length: int = 300) -> str:
    """Normalise whitespace, scrub embedded tokens/keys, and bound length."""

    message = " ".join((raw or "").split())
    message = _SECRET_SCRUB_RE.sub(r"\1***", message)
    if len(message) > max_length:
        message = message[: max_length - 3] + "..."
    return message


def _error_message(status_code: int, raw_body: str) -> str:
    message = raw_body.strip()
    try:
        payload = json.loads(raw_body)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = str(error.get("message") or error.get("status") or message)
        elif isinstance(error, str):
            message = error
        elif payload.get("message"):
            message = str(payload["message"])
    cleaned = sanitize_error_text(message)
    return f"HTTP {status_code}: {cleaned or 'request failed'}"


def _gemini_text(payload: Mapping[str, object]) -> str:
    chunks: list[str] = []
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return ""
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        content = candidate.get("content")
        if not isinstance(content, dict):
            continue
        parts = content.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict) or part.get("thought") is True:
                continue
            text = part.get("text")
            if isinstance(text, str) and text:
                chunks.append(text)
    return "".join(chunks)


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


async def _iter_sse_data(response: httpx.Response) -> AsyncIterator[str]:
    async for line in response.aiter_lines():
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return
        if data:
            yield data


def _sse_error(payload: object, provider: ProviderConfig) -> ProviderError | None:
    if not isinstance(payload, dict) or not payload.get("error"):
        return None
    error = payload["error"]
    if isinstance(error, dict):
        message = str(error.get("message") or error.get("status") or error)
    else:
        message = str(error)
    return ProviderError(provider.name, message[:300])


async def _raise_http_error(provider: ProviderConfig, response: httpx.Response) -> None:
    raw = (await response.aread()).decode("utf-8", "replace")
    raise ProviderError(
        provider.name,
        _error_message(response.status_code, raw),
        response.status_code,
    )


def _assert_sse(response: httpx.Response, provider: ProviderConfig) -> None:
    content_type = response.headers.get("content-type", "").lower()
    if "text/event-stream" not in content_type:
        # A 200 with JSON usually means an API-level error reached us.
        raise ProviderError(
            provider.name,
            f"expected SSE, received {content_type or 'unknown content type'}",
        )


async def stream_provider(
    client: httpx.AsyncClient,
    provider: ProviderConfig,
    messages: Iterable[ChatMessage],
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> AsyncIterator[str]:
    """Yield text chunks from one provider."""

    if not provider.api_key:
        raise ProviderError(provider.name, f"missing {provider.name.upper()}_API_KEY")

    timeout = httpx.Timeout(provider.timeout_s, connect=15.0)

    if provider.name == "gemini":
        model = provider.model.removeprefix("models/")
        url = (
            f"{provider.base_url}/models/{quote(model, safe='')}"
            ":streamGenerateContent?alt=sse"
        )
        body = _gemini_body(
            provider, messages, max_tokens=max_tokens, temperature=temperature
        )
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": USER_AGENT,
            "x-goog-api-key": provider.api_key,
        }
        async with client.stream(
            "POST", url, json=body, headers=headers, timeout=timeout
        ) as response:
            if response.status_code >= 400:
                await _raise_http_error(provider, response)
            _assert_sse(response, provider)
            async for data in _iter_sse_data(response):
                try:
                    payload = json.loads(data)
                except ValueError:
                    continue
                error = _sse_error(payload, provider)
                if error is not None:
                    raise error
                text = _gemini_text(payload)
                if text:
                    yield text
        return

    if provider.name in {"groq", "nvidia"}:
        body = _openai_body(
            provider,
            messages,
            stream=True,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        headers = {
            "Authorization": f"Bearer {provider.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": USER_AGENT,
        }
        url = f"{provider.base_url}/chat/completions"
        async with client.stream(
            "POST", url, json=body, headers=headers, timeout=timeout
        ) as response:
            if response.status_code >= 400:
                await _raise_http_error(provider, response)
            _assert_sse(response, provider)
            async for data in _iter_sse_data(response):
                try:
                    payload = json.loads(data)
                except ValueError:
                    continue
                error = _sse_error(payload, provider)
                if error is not None:
                    raise error
                choices = payload.get("choices") if isinstance(payload, dict) else None
                if not isinstance(choices, list):
                    continue
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    # Reasoning deltas are intentionally not shown to the user.
                    text = _content_text(delta.get("content"))
                    if text:
                        yield text
        return

    raise ProviderError(provider.name, f"unsupported provider: {provider.name}")


async def complete_provider(
    client: httpx.AsyncClient,
    provider: ProviderConfig,
    messages: Iterable[ChatMessage],
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> str:
    """Return a complete (non-streamed) answer from one provider."""

    text, _ = await complete_provider_with_usage(
        client,
        provider,
        messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return text


async def complete_provider_with_usage(
    client: httpx.AsyncClient,
    provider: ProviderConfig,
    messages: Iterable[ChatMessage],
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> tuple[str, ProviderUsage]:
    """Return a complete answer plus the provider's token usage."""

    if not provider.api_key:
        raise ProviderError(provider.name, f"missing {provider.name.upper()}_API_KEY")

    timeout = httpx.Timeout(provider.timeout_s, connect=15.0)

    if provider.name == "gemini":
        model = provider.model.removeprefix("models/")
        url = f"{provider.base_url}/models/{quote(model, safe='')}:generateContent"
        body = _gemini_body(
            provider, messages, max_tokens=max_tokens, temperature=temperature
        )
        headers = {
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "x-goog-api-key": provider.api_key,
        }
        try:
            response = await client.post(
                url, json=body, headers=headers, timeout=timeout
            )
        except httpx.HTTPError as exc:
            raise ProviderError(provider.name, f"network error: {exc}") from exc
        if response.status_code >= 400:
            raise ProviderError(
                provider.name,
                _error_message(response.status_code, response.text),
                response.status_code,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(provider.name, "response was not valid JSON") from exc
        text = _gemini_text(payload).strip()
        if not text:
            raise ProviderError(provider.name, "empty response")
        usage_meta = (
            payload.get("usageMetadata")
            if isinstance(payload.get("usageMetadata"), dict)
            else {}
        )
        usage = ProviderUsage(
            prompt_tokens=int(usage_meta.get("promptTokenCount", 0) or 0),
            completion_tokens=int(usage_meta.get("candidatesTokenCount", 0) or 0),
            total_tokens=int(usage_meta.get("totalTokenCount", 0) or 0),
        )
        return text, usage

    if provider.name in {"groq", "nvidia"}:
        body = _openai_body(
            provider,
            messages,
            stream=False,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        body.pop("stream", None)
        headers = {
            "Authorization": f"Bearer {provider.api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        url = f"{provider.base_url}/chat/completions"
        try:
            response = await client.post(
                url, json=body, headers=headers, timeout=timeout
            )
        except httpx.HTTPError as exc:
            raise ProviderError(provider.name, f"network error: {exc}") from exc
        if response.status_code >= 400:
            raise ProviderError(
                provider.name,
                _error_message(response.status_code, response.text),
                response.status_code,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(provider.name, "response was not valid JSON") from exc
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ProviderError(provider.name, "response contained no choices")
        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            message = {}
        text = _content_text(message.get("content")).strip()
        if not text:
            finish = (
                choice.get("finish_reason", "unknown")
                if isinstance(choice, dict)
                else "unknown"
            )
            raise ProviderError(
                provider.name, f"empty response (finish_reason={finish})"
            )
        usage_payload = (
            payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        )
        usage = ProviderUsage(
            prompt_tokens=int(usage_payload.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage_payload.get("completion_tokens", 0) or 0),
            total_tokens=int(usage_payload.get("total_tokens", 0) or 0),
        )
        return text, usage

    raise ProviderError(provider.name, f"unsupported provider: {provider.name}")
