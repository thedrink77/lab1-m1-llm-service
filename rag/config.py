"""Runtime configuration for the Lab 2 document-QA pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from llm_service.config import BASE_DIR, load_env_file

DEFAULT_INDEX_DIR = BASE_DIR / "data" / "index"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIM = 768
DEFAULT_RERANK_MODEL = "nvidia/nemotron-3.5-rerank-8b"
DEFAULT_RERANK_URL = (
    "https://ai.api.nvidia.com/v1/retrieval/"
    "nvidia/nemotron-3.5-rerank-8b/reranking"
)
# Calibrated on the final 30-question golden set: answerable questions scored
# -2.06 to -1.26, unanswerable questions scored -3.51 to -2.70.  -2.40 is the
# midpoint, leaving 0.34 / 0.30 of margin on each side.  Override with
# RAG_GATE_THRESHOLD after re-running eval.py on a different index.
DEFAULT_GATE_THRESHOLD = -2.40
IDK_ANSWER = "I don't know. I could not find this in the document."


def _read_str(env: Mapping[str, str], key: str, fallback: str) -> str:
    value = env.get(key)
    return value if value not in (None, "") else fallback


def _read_bool(env: Mapping[str, str], key: str, fallback: bool) -> bool:
    value = env.get(key)
    if value in (None, ""):
        return fallback
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _read_int(env: Mapping[str, str], key: str, fallback: int) -> int:
    value = env.get(key)
    if value in (None, ""):
        return fallback
    try:
        return int(float(value))
    except ValueError:
        return fallback


def _read_float(env: Mapping[str, str], key: str, fallback: float) -> float:
    value = env.get(key)
    if value in (None, ""):
        return fallback
    try:
        return float(value)
    except ValueError:
        return fallback


@dataclass(frozen=True)
class RAGSettings:
    enabled: bool
    index_dir: Path
    embedding_model: str
    embedding_dim: int
    embedding_url: str
    rerank_model: str
    rerank_url: str
    bm25_top_k: int
    vector_top_k: int
    rrf_k: int
    fused_top_k: int
    final_top_k: int
    gate_threshold: float
    vector_gate_threshold: float
    answer_max_tokens: int
    rewrite_max_tokens: int
    request_timeout_s: float
    rerank_timeout_s: float
    cache_ttl_s: float
    cache_max_entries: int
    cost_input_per_1m: float
    cost_output_per_1m: float
    max_history_messages: int


@lru_cache(maxsize=1)
def get_rag_settings() -> RAGSettings:
    load_env_file()
    env = os.environ
    index_dir = Path(_read_str(env, "RAG_INDEX_DIR", str(DEFAULT_INDEX_DIR)))
    if not index_dir.is_absolute():
        index_dir = (BASE_DIR / index_dir).resolve()
    return RAGSettings(
        enabled=_read_bool(env, "RAG_ENABLED", True),
        index_dir=index_dir,
        embedding_model=_read_str(
            env, "RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        ),
        embedding_dim=max(
            128, _read_int(env, "RAG_EMBEDDING_DIM", DEFAULT_EMBEDDING_DIM)
        ),
        embedding_url=_read_str(
            env,
            "RAG_EMBEDDING_URL",
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{DEFAULT_EMBEDDING_MODEL}:embedContent",
        ),
        rerank_model=_read_str(env, "RAG_RERANK_MODEL", DEFAULT_RERANK_MODEL),
        rerank_url=_read_str(env, "RAG_RERANK_URL", DEFAULT_RERANK_URL),
        bm25_top_k=max(1, _read_int(env, "RAG_BM25_TOP_K", 20)),
        vector_top_k=max(1, _read_int(env, "RAG_VECTOR_TOP_K", 20)),
        rrf_k=max(1, _read_int(env, "RAG_RRF_K", 60)),
        fused_top_k=max(1, _read_int(env, "RAG_FUSED_TOP_K", 20)),
        final_top_k=max(1, _read_int(env, "RAG_FINAL_TOP_K", 5)),
        gate_threshold=_read_float(env, "RAG_GATE_THRESHOLD", DEFAULT_GATE_THRESHOLD),
        vector_gate_threshold=_read_float(env, "RAG_VECTOR_GATE_THRESHOLD", 0.55),
        answer_max_tokens=max(128, _read_int(env, "RAG_ANSWER_MAX_TOKENS", 700)),
        rewrite_max_tokens=max(32, _read_int(env, "RAG_REWRITE_MAX_TOKENS", 160)),
        request_timeout_s=max(5.0, _read_float(env, "RAG_REQUEST_TIMEOUT_S", 60.0)),
        rerank_timeout_s=max(5.0, _read_float(env, "RAG_RERANK_TIMEOUT_S", 30.0)),
        cache_ttl_s=max(0.0, _read_float(env, "RAG_CACHE_TTL_S", 3600.0)),
        cache_max_entries=max(1, _read_int(env, "RAG_CACHE_MAX_ENTRIES", 512)),
        cost_input_per_1m=max(
            0.0, _read_float(env, "RAG_COST_INPUT_PER_1M", 0.10)
        ),
        cost_output_per_1m=max(
            0.0, _read_float(env, "RAG_COST_OUTPUT_PER_1M", 0.40)
        ),
        max_history_messages=max(
            2, _read_int(env, "RAG_MAX_HISTORY_MESSAGES", 8)
        ),
    )
