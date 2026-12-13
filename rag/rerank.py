"""NVIDIA NIM reranker adapter."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Sequence

import httpx

from llm_service.providers import sanitize_error_text

from .config import RAGSettings

logger = logging.getLogger("rag.rerank")


class RerankError(RuntimeError):
    pass


@dataclass
class RerankOutcome:
    rankings: list[tuple[int, float]] = field(default_factory=list)
    prompt_tokens: int = 0
    total_tokens: int = 0

    @property
    def best_score(self) -> float:
        return self.rankings[0][1] if self.rankings else float("-inf")


async def rerank_passages(
    client: httpx.AsyncClient,
    settings: RAGSettings,
    query: str,
    passages: Sequence[str],
    api_key: str,
    *,
    attempts: int = 3,
) -> RerankOutcome:
    if not api_key:
        raise RerankError("NVIDIA_API_KEY is not configured")
    if not passages:
        return RerankOutcome()
    payload = {
        "model": settings.rerank_model,
        "query": {"text": query},
        "passages": [{"text": passage} for passage in passages],
        "truncate": "END",
    }
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = await client.post(
                settings.rerank_url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=settings.rerank_timeout_s,
            )
            if response.status_code in {429, 500, 502, 503, 504}:
                raise httpx.HTTPStatusError(
                    f"retryable HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
            if response.status_code >= 400:
                detail = sanitize_error_text(response.text)
                raise RerankError(
                    f"HTTP {response.status_code}: {detail or 'rerank request failed'}"
                )
            body = response.json()
            raw_rankings = body.get("rankings")
            if not isinstance(raw_rankings, list):
                raise RerankError("response did not contain rankings")
            rankings: list[tuple[int, float]] = []
            for item in raw_rankings:
                if not isinstance(item, dict):
                    continue
                index = int(item.get("index", -1))
                score = item.get("logit", item.get("score"))
                if score is None or index < 0 or index >= len(passages):
                    continue
                rankings.append((index, float(score)))
            if not rankings:
                raise RerankError("reranker returned no usable rankings")
            rankings.sort(key=lambda pair: pair[1], reverse=True)
            usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
            return RerankOutcome(
                rankings=rankings,
                prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                total_tokens=int(usage.get("total_tokens", 0) or 0),
            )
        except Exception as exc:  # noqa: BLE001 - retry boundary
            last_error = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(0.8 * (2**attempt))
    raise RerankError(f"rerank failed: {last_error}")
