"""BM25-only baseline used by ``eval.py`` for the before/after comparison.

The baseline deliberately keeps the simplest useful pipeline:

    BM25 top-5 -> answer model -> citations from the markers it wrote

It has no query rewrite, no vector search, no reranker and no confidence gate.
That makes the delta in the evaluation report measure the Lab 2 additions, not
a different answer model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import httpx

from llm_service.providers import ProviderUsage
from llm_service.router import AllProvidersFailed, LLMRouter

from .index import Chunk, RagIndex
from .pipeline import (
    IDK_ANSWER,
    _IDK_RE,
    _build_citations,
    _sanitize_answer,
    RagResult,
    RagUnavailable,
)

BASELINE_SYSTEM_PROMPT = (
    "You are a helpful assistant for a college syllabus. Answer the question "
    "using the excerpts supplied by the user. Cite the excerpt number in "
    "square brackets after each factual claim, for example [1]. Be concise."
)


@dataclass
class BaselinePipeline:
    index: RagIndex
    router: LLMRouter
    client: httpx.AsyncClient
    top_k: int = 5

    async def answer(
        self,
        question: str,
        history: Sequence[dict[str, str]] | None = None,
    ) -> RagResult:
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be blank")
        started = time.perf_counter()
        indices = self.index.bm25_ranking(question, top_k=self.top_k)
        chunks: list[Chunk] = self.index.by_indices(indices)
        top_ids = [chunk.id for chunk in chunks]
        top_pages = [chunk.page for chunk in chunks]
        base = {
            "search_question": question,
            "top_ids": top_ids,
            "top_pages": top_pages,
            "retrieved_ids": top_ids,
            "retrieved_pages": top_pages,
        }
        if not chunks:
            result = RagResult(
                answer=IDK_ANSWER,
                found=False,
                citations=[],
                latency_ms=int((time.perf_counter() - started) * 1000),
                **base,
            )
            return result

        excerpts = "\n\n".join(
            f"[{number}] {chunk.content}"
            for number, chunk in enumerate(chunks, start=1)
        )
        messages = [
            {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Excerpts:\n{excerpts}\n\n"
                    "Answer:"
                ),
            },
        ]
        try:
            completion = await self.router.complete_messages(
                messages, max_tokens=700, temperature=0.0
            )
        except AllProvidersFailed as exc:
            raise RagUnavailable(str(exc)) from exc

        raw = completion.text.strip()
        if not raw or _IDK_RE.search(raw):
            result = RagResult(
                answer=IDK_ANSWER,
                found=False,
                citations=[],
                provider=completion.provider,
                latency_ms=int((time.perf_counter() - started) * 1000),
                answer_called=True,
                prompt_tokens=completion.usage.prompt_tokens,
                completion_tokens=completion.usage.completion_tokens,
                **base,
            )
            return result

        citations = _build_citations(raw, chunks, question)
        answer_text = _sanitize_answer(raw, {chunk.page for chunk in chunks}) or raw
        return RagResult(
            answer=answer_text,
            found=True,
            citations=citations,
            provider=completion.provider,
            latency_ms=int((time.perf_counter() - started) * 1000),
            answer_called=True,
            prompt_tokens=completion.usage.prompt_tokens,
            completion_tokens=completion.usage.completion_tokens,
            sent_ids=top_ids,
            sent_pages=top_pages,
            **base,
        )
