"""The /answer pipeline: rewrite -> hybrid retrieve -> rerank -> gate -> answer."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import httpx

from llm_service.cache import TTLCache
from llm_service.providers import ProviderUsage
from llm_service.router import AllProvidersFailed, LLMRouter

from .config import IDK_ANSWER, RAGSettings
from .embeddings import EmbeddingError, embed_query
from .index import Chunk, RagIndex, tokenize
from .rerank import RerankError, rerank_passages
from .rewrite import RewriteResult, rewrite_question

logger = logging.getLogger("rag.pipeline")

ANSWER_SYSTEM_PROMPT = (
    "You answer questions about a college syllabus using only the numbered "
    "excerpts supplied by the user. Follow these rules strictly:\n"
    "1. If the excerpts do not contain the answer, reply exactly: "
    f"{IDK_ANSWER}\n"
    "2. Do not use outside knowledge, guess, or fill gaps.\n"
    "3. Cite every factual claim with the excerpt number in square brackets, "
    "for example [1] or [2][3].\n"
    "4. Do not write page numbers or source names; the API adds citations.\n"
    "5. Be concise: one to three sentences unless the question asks for a list."
)

_PAGE_REF_RE = re.compile(
    r"(?:\[\s*(?:p\.?|page)\s*(\d+)\s*\]"
    r"|\(\s*(?:p\.?|page)\s*(\d+)\s*\)"
    r"|\bp\.\s*(\d+)\b"
    r"|(?i:\bpage\s+)(\d+)\b)"
)
_MARKER_RE = re.compile(r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
_IDK_RE = re.compile(
    r"^\s*i\s*(?:do not|don't)\s+know\b|"
    r"^\s*i\s+could\s+not\s+find\b|"
    r"not\s+in\s+the\s+document",
    re.IGNORECASE,
)


class RagUnavailable(RuntimeError):
    """The answer model or its configuration is unavailable."""


@dataclass(frozen=True)
class Citation:
    source: str
    page: int
    quote: str

    def as_dict(self) -> dict[str, object]:
        return {"source": self.source, "page": self.page, "quote": self.quote}


@dataclass
class RagResult:
    answer: str
    found: bool
    citations: list[Citation]
    provider: str = ""
    cached: bool = False
    latency_ms: int = 0
    rewrite_ms: int = 0
    retrieval_ms: int = 0
    rerank_ms: int = 0
    answer_ms: int = 0
    search_question: str = ""
    gate_score: float | None = None
    rerank_ok: bool = False
    retrieved_ids: list[str] = field(default_factory=list)
    retrieved_pages: list[int] = field(default_factory=list)
    top_ids: list[str] = field(default_factory=list)
    top_pages: list[int] = field(default_factory=list)
    sent_ids: list[str] = field(default_factory=list)
    sent_pages: list[int] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rerank_tokens: int = 0
    answer_called: bool = False
    attempts: list[dict[str, str]] = field(default_factory=list)

    def public(self) -> dict[str, object]:
        return {
            "answer": self.answer,
            "found": self.found,
            "citations": [citation.as_dict() for citation in self.citations],
        }

    def to_cache(self) -> str:
        payload = asdict(self)
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def from_cache(cls, raw: str) -> "RagResult":
        payload = json.loads(raw)
        citations = [
            Citation(
                source=str(item["source"]),
                page=int(item["page"]),
                quote=str(item["quote"]),
            )
            for item in payload.get("citations", [])
        ]
        payload["citations"] = citations
        result = cls(**payload)
        result.cached = True
        result.latency_ms = 0
        return result


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _sentence_candidates(content: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+", content)
    return [part.strip() for part in parts if part.strip()]


def _select_quote(
    content: str, query: str, answer_text: str = "", *, max_words: int = 55
) -> str:
    """Return an exact substring of ``content`` that best supports the answer."""

    query_terms = set(tokenize(query))
    answer_terms = set(tokenize(answer_text))
    numbered_terms = {term for term in answer_terms if any(ch.isdigit() for ch in term)}
    candidates = _sentence_candidates(content) or [content]
    best = candidates[0]
    best_score = -1
    for candidate in candidates:
        terms = set(tokenize(candidate))
        # Answer terms matter more than query terms: a citation should contain
        # the number or fact the answer just stated, not merely the course name.
        # Numbered terms (CO2, PO2, 24BSPH203) are the strongest signal.
        score = (
            len(query_terms & terms)
            + 2 * len(answer_terms & terms)
            + 2 * len(numbered_terms & terms)
        )
        if score > best_score:
            best = candidate
            best_score = score
    tokens = best.split()
    if len(tokens) > max_words:
        best = " ".join(tokens[:max_words])
    # Keep the quote verbatim.  If punctuation normalisation ever breaks the
    # substring contract, fall back to a prefix of the stored content.
    if best and best in content:
        return best
    return content[:300].strip()


def _support_overlap(chunk: Chunk, answer_text: str) -> int:
    """How many meaningful answer terms appear in this chunk's body."""

    answer_terms = set(tokenize(answer_text))
    content_terms = set(tokenize(chunk.content))
    return len(answer_terms & content_terms)


def _build_citations(
    answer_text: str, chunks: Sequence[Chunk], query: str
) -> list[Citation]:
    references: list[int] = []
    for match in _MARKER_RE.finditer(answer_text):
        for piece in match.group(1).split(","):
            try:
                number = int(piece.strip())
            except ValueError:
                continue
            if 1 <= number <= len(chunks) and (number - 1) not in references:
                references.append(number - 1)

    # The answer model sometimes cites the wrong excerpt, or cites every
    # excerpt it saw.  Keep its markers only when the quoted chunk actually
    # contains terms from the answer.  If none of the markers are supported,
    # fall back to the sent chunk with the strongest answer overlap.
    supported = [index for index in references if _support_overlap(chunks[index], answer_text) > 0]
    if not supported:
        scored = sorted(
            range(len(chunks)),
            key=lambda index: _support_overlap(chunks[index], answer_text),
            reverse=True,
        )
        if scored and _support_overlap(chunks[scored[0]], answer_text) > 0:
            supported = [scored[0]]
        elif references:
            supported = [references[0]]
        else:
            supported = [0]

    citations: list[Citation] = []
    seen_pages: set[int] = set()
    for index in supported:
        chunk = chunks[index]
        if chunk.page in seen_pages:
            continue
        quote = _select_quote(chunk.content, query, answer_text)
        seen_pages.add(chunk.page)
        citations.append(Citation(source=chunk.source, page=chunk.page, quote=quote))
        if len(citations) >= 3:
            break
    return citations


def _sanitize_answer(answer_text: str, sent_pages: set[int]) -> str:
    def replace_page(match: re.Match[str]) -> str:
        page = next((int(group) for group in match.groups() if group), -1)
        return match.group(0) if page in sent_pages else ""

    text = _PAGE_REF_RE.sub(replace_page, answer_text)
    text = _MARKER_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    return text


def _context_block(chunks: Sequence[Chunk]) -> str:
    lines: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{index}] {chunk.source} | p.{chunk.page} | {chunk.section}\n"
            f"{chunk.content}"
        )
    return "\n\n".join(lines)


def _cache_key(index: RagIndex, question: str, history: Sequence[dict[str, str]]) -> str:
    history_hash = hashlib.sha256(
        json.dumps(list(history), ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    question_hash = hashlib.sha256(_normalise(question).encode("utf-8")).hexdigest()[:24]
    return f"answer:{index.chunk_hash[:12]}:{question_hash}:{history_hash}"


class RAGPipeline:
    def __init__(
        self,
        settings: RAGSettings,
        index: RagIndex,
        router: LLMRouter,
        cache: TTLCache,
        client: httpx.AsyncClient,
        *,
        gemini_api_key: str = "",
        nvidia_api_key: str = "",
        embed_fn=embed_query,
        rerank_fn=rerank_passages,
        rewrite_fn=rewrite_question,
    ) -> None:
        self.settings = settings
        self.index = index
        self.router = router
        self.cache = cache
        self.client = client
        self.gemini_api_key = gemini_api_key
        self.nvidia_api_key = nvidia_api_key
        self._embed_fn = embed_fn
        self._rerank_fn = rerank_fn
        self._rewrite_fn = rewrite_fn

    async def answer(
        self,
        question: str,
        history: Sequence[dict[str, str]] | None = None,
        *,
        use_cache: bool = True,
    ) -> RagResult:
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be blank")
        history = list(history or [])
        cache_key = _cache_key(self.index, question, history)
        if use_cache:
            entry = self.cache.get(cache_key)
            if entry is not None:
                try:
                    return RagResult.from_cache(entry.value)
                except (ValueError, TypeError):
                    logger.warning("discarding corrupt cached answer")

        started = time.perf_counter()
        rewrite = await self._rewrite_fn(
            self.router, self.settings, question, history
        )
        rewrite_ms = int((time.perf_counter() - started) * 1000)
        search_question = rewrite.text or question

        query_vector: list[float] | None = None
        if self.gemini_api_key:
            try:
                query_vector = await self._embed_fn(
                    self.client,
                    self.settings,
                    search_question,
                    self.gemini_api_key,
                )
            except EmbeddingError as exc:
                logger.warning("query embedding failed; using BM25 only: %s", exc)

        retrieval_started = time.perf_counter()
        bm25_ranking = self.index.bm25_ranking(
            search_question, top_k=self.settings.bm25_top_k
        )
        vector_ranking = (
            self.index.vector_ranking(query_vector, top_k=self.settings.vector_top_k)
            if query_vector
            else []
        )
        fused = self.index.rrf_fuse(
            [ranking for ranking in (bm25_ranking, vector_ranking) if ranking],
            top_k=self.settings.fused_top_k,
            k=self.settings.rrf_k,
        )
        retrieval_ms = int((time.perf_counter() - retrieval_started) * 1000)
        base_result = {
            "search_question": search_question,
            "rewrite_ms": rewrite_ms,
            "retrieval_ms": retrieval_ms,
            "retrieved_ids": [self.index.chunks[index].id for index in fused],
            "retrieved_pages": [
                self.index.chunks[index].page for index in fused
            ],
            "prompt_tokens": rewrite.usage.prompt_tokens,
            "completion_tokens": rewrite.usage.completion_tokens,
        }
        if not fused:
            result = self._idk(**base_result, gate_score=None, rerank_ok=False)
            result.latency_ms = int((time.perf_counter() - started) * 1000)
            return result

        candidates = self.index.by_indices(fused)
        rerank_started = time.perf_counter()
        rerank_ok = False
        rerank_score: float | None = None
        rerank_tokens = 0
        reranked_indices: list[int] = []
        try:
            outcome = await self._rerank_fn(
                self.client,
                self.settings,
                search_question,
                [chunk.text for chunk in candidates],
                self.nvidia_api_key,
            )
            # The chunk header carries the course name, page and section, so it
            # helps a reranker distinguish "Module 3 of Matrices" from "Module 1"
            # of the same course.  Keep the body separately for quoting.
            reranked_indices = [fused[item[0]] for item in outcome.rankings]
            rerank_score = outcome.best_score
            rerank_tokens = outcome.total_tokens
            rerank_ok = bool(reranked_indices)
        except RerankError as exc:
            logger.warning("rerank failed; using RRF order: %s", exc)
        rerank_ms = int((time.perf_counter() - rerank_started) * 1000)

        if rerank_ok:
            top_indices = reranked_indices[: self.settings.final_top_k]
            gate_score = rerank_score
            gated = gate_score is None or gate_score < self.settings.gate_threshold
        else:
            top_indices = fused[: self.settings.final_top_k]
            gate_score = None
            if query_vector is not None and top_indices:
                vector_scores = self.index.vector_scores(query_vector)
                gate_score = float(max(vector_scores[index] for index in top_indices))
            gated = gate_score is None or gate_score < self.settings.vector_gate_threshold

        top_chunks = self.index.by_indices(top_indices)
        base_result.update(
            {
                "rerank_ms": rerank_ms,
                "rerank_ok": rerank_ok,
                "gate_score": gate_score,
                "rerank_tokens": rerank_tokens,
                "top_ids": [chunk.id for chunk in top_chunks],
                "top_pages": [chunk.page for chunk in top_chunks],
            }
        )
        if gated:
            result = self._idk(**base_result)
            result.latency_ms = int((time.perf_counter() - started) * 1000)
            return result

        sent_chunks = top_chunks
        sent_ids = [chunk.id for chunk in sent_chunks]
        sent_pages = {chunk.page for chunk in sent_chunks}
        messages = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {search_question}\n\n"
                    f"Excerpts:\n{_context_block(sent_chunks)}\n\n"
                    "Answer:"
                ),
            },
        ]
        answer_started = time.perf_counter()
        try:
            completion = await self.router.complete_messages(
                messages,
                max_tokens=self.settings.answer_max_tokens,
                temperature=0.0,
            )
        except AllProvidersFailed as exc:
            raise RagUnavailable(str(exc)) from exc
        answer_ms = int((time.perf_counter() - answer_started) * 1000)

        prompt_tokens = base_result["prompt_tokens"] + completion.usage.prompt_tokens
        completion_tokens = (
            base_result["completion_tokens"] + completion.usage.completion_tokens
        )
        base_result.update(
            {
                "answer_ms": answer_ms,
                "answer_called": True,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "sent_ids": sent_ids,
                "sent_pages": sorted(sent_pages),
                "provider": completion.provider,
                "attempts": [
                    {"provider": attempt.provider, "error": attempt.error}
                    for attempt in completion.attempts
                ],
            }
        )

        raw_answer = completion.text.strip()
        if not raw_answer or _IDK_RE.search(raw_answer):
            result = self._idk(**base_result)
        else:
            citations = _build_citations(raw_answer, sent_chunks, search_question)
            answer_text = _sanitize_answer(raw_answer, sent_pages)
            if not answer_text:
                result = self._idk(**base_result)
            else:
                result = RagResult(
                    answer=answer_text,
                    found=True,
                    citations=citations,
                    **base_result,
                )

        result.latency_ms = int((time.perf_counter() - started) * 1000)
        if use_cache:
            self.cache.set(
                cache_key, result.to_cache(), result.provider or "rag-gate"
            )
        return result

    def _idk(self, **kwargs: Any) -> RagResult:
        result = RagResult(
            answer=IDK_ANSWER,
            found=False,
            citations=[],
            **kwargs,
        )
        return result


def build_pipeline(
    settings: RAGSettings,
    router: LLMRouter,
    cache: TTLCache,
    client: httpx.AsyncClient,
    *,
    gemini_api_key: str = "",
    nvidia_api_key: str = "",
) -> RAGPipeline:
    index = RagIndex.load(settings.index_dir)
    return RAGPipeline(
        settings,
        index,
        router,
        cache,
        client,
        gemini_api_key=gemini_api_key,
        nvidia_api_key=nvidia_api_key,
    )
