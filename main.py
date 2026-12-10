"""FastAPI entrypoint for the Lab 1 (M1) resilient LLM service.

Endpoints
---------
GET  /         Temporary browser playground (static/index.html).
POST /chat     Stream an answer word by word (SSE), with fallback + cache.
POST /extract  Extract {name, amount, date} from messy text, with fallback + cache.
GET  /health   Provider configuration and cache statistics.
DELETE /cache  Clear the in-memory cache.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import date as DateType
from pathlib import Path
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from llm_service import __version__
from llm_service.cache import TTLCache
from llm_service.config import get_settings
from llm_service.providers import USER_AGENT
from llm_service.router import (
    AllProvidersFailed,
    Attempt,
    DoneEvent,
    ErrorEvent,
    LLMRouter,
    MetaEvent,
    TokenEvent,
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("llm_service")

APP_SETTINGS = get_settings()
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=32_000,
        examples=["Explain the difference between concurrency and parallelism."],
    )
    stream: bool = Field(
        default=True,
        description="true = Server-Sent Events (word by word); false = one JSON response",
    )
    use_cache: bool = Field(
        default=True, description="Return a saved answer if available"
    )

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        return value


class ExtractRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=32_000,
        examples=["Rahul paid 500 rupees on 3 Dec"],
    )
    use_cache: bool = Field(
        default=True, description="Return saved extraction if available"
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be blank")
        return value


class PaymentResponse(BaseModel):
    name: str | None = None
    amount: int | float | None = None
    date: DateType | None = None


class ExtractionResponse(BaseModel):
    # Original single-payment fields, kept for existing clients.
    name: str | None = None
    amount: int | float | None = None
    date: DateType | None = None
    # New: one entry per payer, plus any validation warnings.
    payments: list[PaymentResponse] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    cache = TTLCache(settings.cache_ttl_s, settings.cache_max_entries)
    client = httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(settings.request_timeout_s, connect=15.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )
    router = LLMRouter(
        settings.providers,
        cache,
        client,
        settings.system_prompt,
        cache_replay_delay_s=settings.cache_replay_delay_s,
    )

    app.state.settings = settings
    app.state.cache = cache
    app.state.router = router

    logger.info(
        "starting service v%s | fallback order: %s",
        __version__,
        " -> ".join(p.name for p in router.providers) or "(none configured)",
    )
    for provider in settings.providers:
        logger.info(
            "provider %-7s model=%-45s configured=%s",
            provider.name,
            provider.model,
            "yes" if provider.configured else "no",
        )

    try:
        yield
    finally:
        await client.aclose()
        logger.info("http client closed")


app = FastAPI(
    title="Lab 1 M1 - Resilient LLM Service",
    description=(
        "Streaming chat with Gemini -> Groq -> NVIDIA fallback, "
        "structured extraction, and a TTL cache."
    ),
    version=__version__,
    lifespan=lifespan,
)

if APP_SETTINGS.allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(APP_SETTINGS.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Provider", "X-Cache", "X-Latency-Ms"],
    )

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _attempts(attempts: tuple[Attempt, ...] | list[Attempt]) -> list[dict[str, str]]:
    return [
        {"provider": attempt.provider, "error": attempt.error} for attempt in attempts
    ]


def _sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _stream_events(
    router: LLMRouter, message: str, use_cache: bool
) -> AsyncIterator[str]:
    try:
        async for event in router.stream_chat(message, use_cache=use_cache):
            if isinstance(event, MetaEvent):
                yield _sse(
                    "meta",
                    {
                        "provider": event.provider,
                        "cached": event.cached,
                        "attempts": _attempts(event.attempts),
                    },
                )
            elif isinstance(event, TokenEvent):
                yield _sse("token", {"token": event.token})
            elif isinstance(event, DoneEvent):
                yield _sse(
                    "done",
                    {
                        "provider": event.provider,
                        "cached": event.cached,
                        "latency_ms": event.latency_ms,
                        "attempts": _attempts(event.attempts),
                    },
                )
            elif isinstance(event, ErrorEvent):
                yield _sse(
                    "error",
                    {
                        "message": event.message,
                        "attempts": _attempts(event.attempts),
                    },
                )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - last-resort SSE boundary
        logger.exception("unexpected error while streaming /chat")
        yield _sse(
            "error",
            {
                "message": "Internal server error while generating the answer.",
                "attempts": [],
            },
        )


@app.get("/", include_in_schema=False)
async def root() -> Response:
    """Serve the temporary playground UI (JSON metadata if it is absent)."""

    index = STATIC_DIR / "index.html"
    if index.is_file():
        return FileResponse(index)
    return JSONResponse(
        {
            "service": "Lab 1 M1 - Resilient LLM Service",
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "endpoints": {
                "POST /chat": "Streaming chat (SSE) with fallback and cache",
                "POST /extract": "Extract name, amount and date as JSON",
                "GET /health": "Provider and cache status",
                "DELETE /cache": "Clear the in-memory cache",
            },
        }
    )


@app.get("/health", tags=["meta"])
async def health(request: Request) -> dict[str, object]:
    router: LLMRouter = request.app.state.router
    settings = request.app.state.settings
    return {
        "status": "ok",
        "version": __version__,
        "fallback_order": [provider.name for provider in router.providers],
        "providers": [
            {
                "name": provider.name,
                "label": provider.label,
                "model": provider.model,
                "enabled": provider.enabled,
                "configured": provider.configured,
                "in_fallback_chain": provider in router.providers,
            }
            for provider in settings.providers
        ],
        "cache": router.cache_stats(),
    }


@app.post("/chat", tags=["chat"])
async def chat(payload: ChatRequest, request: Request):
    """Ask a question.  By default the answer streams as Server-Sent Events."""

    router: LLMRouter = request.app.state.router
    if not router.available:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM providers are configured. Set GEMINI_API_KEY, "
                "GROQ_API_KEY or NVIDIA_API_KEY in the environment."
            ),
        )

    if not payload.stream:
        try:
            result = await router.complete_chat(
                payload.message, use_cache=payload.use_cache
            )
        except AllProvidersFailed as exc:
            raise HTTPException(
                status_code=502,
                detail={"error": str(exc), "attempts": _attempts(exc.attempts)},
            ) from exc
        return JSONResponse(
            {
                "answer": result.text,
                "provider": result.provider,
                "cached": result.cached,
                "latency_ms": result.latency_ms,
                "attempts": _attempts(result.attempts),
            },
            headers={
                "X-Provider": result.provider,
                "X-Cache": "HIT" if result.cached else "MISS",
                "X-Latency-Ms": str(result.latency_ms),
            },
        )

    return StreamingResponse(
        _stream_events(router, payload.message, payload.use_cache),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@app.post(
    "/extract",
    response_model=ExtractionResponse,
    tags=["extract"],
)
async def extract(
    payload: ExtractRequest, request: Request, response: Response
) -> ExtractionResponse:
    """Turn messy text into clean JSON: name, amount and date."""

    router: LLMRouter = request.app.state.router
    if not router.available:
        raise HTTPException(
            status_code=503,
            detail=(
                "No LLM providers are configured. Set GEMINI_API_KEY, "
                "GROQ_API_KEY or NVIDIA_API_KEY in the environment."
            ),
        )

    try:
        result = await router.extract(payload.text, use_cache=payload.use_cache)
    except AllProvidersFailed as exc:
        raise HTTPException(
            status_code=502,
            detail={"error": str(exc), "attempts": _attempts(exc.attempts)},
        ) from exc

    response.headers["X-Provider"] = result.provider
    response.headers["X-Cache"] = "HIT" if result.cached else "MISS"
    response.headers["X-Latency-Ms"] = str(result.latency_ms)
    return ExtractionResponse(**result.data)


@app.delete("/cache", tags=["meta"])
async def clear_cache(request: Request) -> dict[str, object]:
    router: LLMRouter = request.app.state.router
    cleared = router.clear_cache()
    return {"cleared": cleared, "cache": router.cache_stats()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
