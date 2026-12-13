"""Gemini query embeddings for the RAG pipeline."""

from __future__ import annotations

import asyncio
import logging

import httpx

from llm_service.providers import sanitize_error_text

from .config import RAGSettings

logger = logging.getLogger("rag.embeddings")


class EmbeddingError(RuntimeError):
    pass


async def embed_query(
    client: httpx.AsyncClient,
    settings: RAGSettings,
    text: str,
    api_key: str,
    *,
    attempts: int = 3,
) -> list[float]:
    if not api_key:
        raise EmbeddingError("GEMINI_API_KEY is not configured")
    payload = {
        "model": f"models/{settings.embedding_model}",
        "content": {"parts": [{"text": text}]},
        "taskType": "RETRIEVAL_QUERY",
        "outputDimensionality": settings.embedding_dim,
    }
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = await client.post(
                settings.embedding_url,
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=settings.request_timeout_s,
            )
            if response.status_code in {429, 500, 502, 503, 504}:
                raise httpx.HTTPStatusError(
                    f"retryable HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
            if response.status_code >= 400:
                detail = sanitize_error_text(response.text)
                raise EmbeddingError(
                    f"HTTP {response.status_code}: {detail or 'embedding request failed'}"
                )
            values = response.json().get("embedding", {}).get("values", [])
            if len(values) != settings.embedding_dim:
                raise EmbeddingError(
                    f"expected {settings.embedding_dim} dims, got {len(values)}"
                )
            return [float(value) for value in values]
        except Exception as exc:  # noqa: BLE001 - retry boundary
            last_error = exc
            if attempt + 1 < attempts:
                await asyncio.sleep(0.8 * (2**attempt))
    raise EmbeddingError(f"query embedding failed: {last_error}")
