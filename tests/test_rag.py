from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from llm_service.cache import TTLCache
from llm_service.providers import ProviderUsage
from llm_service.router import RawCompletion
from rag.config import get_rag_settings
from rag.index import BM25, Chunk, RagIndex, tokenize
from rag.pipeline import (
    IDK_ANSWER,
    Citation,
    RAGPipeline,
    RagResult,
    _build_citations,
    _sanitize_answer,
    _select_quote,
)
from rag.rerank import RerankOutcome
from rag.rewrite import RewriteResult, _clean_rewrite


def make_chunk(
    chunk_id: str,
    page: int,
    content: str,
    section: str = "Module 1: Test",
    source: str = "Test Syllabus (digital PDF)",
) -> Chunk:
    header = f"[{source} | p.{page} | {section}]"
    return Chunk(
        id=chunk_id,
        document_id="digital",
        source=source,
        page=page,
        section=section,
        kind="text",
        header=header,
        content=content,
        text=f"{header}\n{content}",
        word_count=len(content.split()),
    )


def make_index() -> RagIndex:
    chunks = [
        make_chunk(
            "c1",
            42,
            "Course metadata table for DISCRETE STRUCTURES. "
            "lecture hours 3, tutorial hours 1, contact periods 4, credits 4.",
        ),
        make_chunk(
            "c2",
            43,
            "The total number of periods for Discrete Structures is 60 periods.",
            section="Total periods",
        ),
        make_chunk(
            "c3",
            3,
            "Semester II curriculum table. 24BSMA201 - Discrete Structures; "
            "contact periods 4, credits 4.",
            section="Semester II",
        ),
    ]
    vectors = __import__("numpy").array(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype="float32"
    )
    return RagIndex(
        chunks=chunks,
        vectors=vectors,
        manifest={
            "chunk_hash": "a" * 64,
            "embedding_dim": 2,
            "chunk_count": len(chunks),
        },
        bm25=BM25([tokenize(chunk.text) for chunk in chunks]),
    )


class FakeRouter:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls: list[list[dict[str, str]]] = []

    async def complete_messages(self, messages, **kwargs):
        self.calls.append(list(messages))
        return RawCompletion(
            text=self.answer,
            provider="fake",
            latency_ms=5,
            attempts=[],
            usage=ProviderUsage(
                prompt_tokens=100, completion_tokens=10, total_tokens=110
            ),
        )


async def fake_rewrite(router, settings, question, history):
    if not history:
        return RewriteResult(text=question, rewritten=False)
    return RewriteResult(
        text="How many credits does Discrete Structures carry?",
        rewritten=True,
        provider="fake",
        latency_ms=1,
        usage=ProviderUsage(prompt_tokens=20, completion_tokens=4, total_tokens=24),
    )


async def fake_embed(client, settings, text, api_key, **kwargs):
    return [1.0, 0.0]


async def fake_rerank(client, settings, query, passages, api_key, **kwargs):
    return RerankOutcome(
        rankings=[(0, -0.2), (1, -2.0)],
        prompt_tokens=50,
        total_tokens=50,
    )


async def low_rerank(client, settings, query, passages, api_key, **kwargs):
    return RerankOutcome(rankings=[(0, -5.0), (1, -6.0)], total_tokens=50)


def make_pipeline(
    router: FakeRouter, *, rerank_fn=fake_rerank, cache: TTLCache | None = None
) -> RAGPipeline:
    settings = replace(
        get_rag_settings(),
        enabled=True,
        gate_threshold=-2.4,
        final_top_k=2,
        bm25_top_k=3,
        vector_top_k=3,
        fused_top_k=3,
        embedding_dim=2,
        cache_ttl_s=0,
    )
    return RAGPipeline(
        settings,
        make_index(),
        router,
        cache or TTLCache(ttl_s=0),
        httpx.AsyncClient(),
        gemini_api_key="test-gemini",
        nvidia_api_key="test-nvidia",
        embed_fn=fake_embed,
        rerank_fn=rerank_fn,
        rewrite_fn=fake_rewrite,
    )


class BM25AndRRFTests(unittest.TestCase):
    def test_bm25_prefers_the_chunks_with_the_query_terms(self):
        index = make_index()
        ranking = index.bm25_ranking("credits for Discrete Structures", top_k=3)
        self.assertIn(0, ranking[:2])
        self.assertNotEqual(ranking[0], 1)

    def test_rrf_fuses_two_rankings(self):
        fused = RagIndex.rrf_fuse([[0, 1, 2], [2, 1]], top_k=3, k=60)
        self.assertEqual(set(fused), {0, 1, 2})
        self.assertEqual(len(fused), 3)

    def test_rrf_is_deterministic_with_a_single_ranking(self):
        self.assertEqual(RagIndex.rrf_fuse([[2, 0, 1]], top_k=2, k=60), [2, 0])


class RewriteTests(unittest.TestCase):
    def test_clean_rewrite_strips_labels_and_quotes(self):
        self.assertEqual(
            _clean_rewrite('Standalone question: "How many credits does it carry?"', "x"),
            "How many credits does it carry?",
        )

    def test_clean_rewrite_rejects_an_idk_answer(self):
        self.assertEqual(
            _clean_rewrite("I don't know. I could not find this.", "original"),
            "original",
        )


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncTearDown(self):
        # Pipelines create a client; close any that were opened by the tests.
        for pipeline in getattr(self, "_pipelines", []):
            await pipeline.client.aclose()

    def pipeline(self, router, **kwargs):
        pipeline = make_pipeline(router, **kwargs)
        self._pipelines = getattr(self, "_pipelines", []) + [pipeline]
        return pipeline

    async def test_answer_builds_citations_from_sent_chunks_only(self):
        router = FakeRouter("Discrete Structures carries 4 credits [1]. See page 99.")
        pipeline = self.pipeline(router)
        result = await pipeline.answer(
            "How many credits does Discrete Structures carry?", use_cache=False
        )
        self.assertTrue(result.found)
        self.assertIn(result.citations[0].page, result.sent_pages)
        cited_chunk = next(
            chunk
            for chunk in pipeline.index.chunks
            if chunk.page == result.citations[0].page
        )
        self.assertIn(result.citations[0].quote, cited_chunk.content)
        self.assertNotIn("99", result.answer)
        self.assertNotIn("[1]", result.answer)
        self.assertEqual(result.sent_ids, result.top_ids)

    async def test_gate_returns_idk_without_calling_the_answer_model(self):
        router = FakeRouter("This should not be called.")
        pipeline = self.pipeline(router, rerank_fn=low_rerank)
        result = await pipeline.answer("What is the hostel fee?", use_cache=False)
        self.assertFalse(result.found)
        self.assertEqual(result.answer, IDK_ANSWER)
        self.assertEqual(result.citations, [])
        self.assertFalse(result.answer_called)
        self.assertEqual(router.calls, [])

    async def test_follow_up_uses_the_rewritten_question(self):
        router = FakeRouter("Discrete Structures carries 4 credits [1].")
        pipeline = self.pipeline(router)
        result = await pipeline.answer(
            "How many credits does it carry?",
            history=[
                {"role": "user", "content": "Tell me about Discrete Structures."},
                {"role": "assistant", "content": "It is a 4-credit course."},
            ],
            use_cache=False,
        )
        self.assertEqual(
            result.search_question,
            "How many credits does Discrete Structures carry?",
        )
        self.assertIn("Discrete Structures", router.calls[-1][-1]["content"])
        self.assertNotIn("does it carry", router.calls[-1][-1]["content"])

    async def test_answer_without_citations_still_returns_a_sent_chunk(self):
        router = FakeRouter("Discrete Structures carries 4 credits.")
        pipeline = self.pipeline(router)
        result = await pipeline.answer(
            "How many credits does Discrete Structures carry?", use_cache=False
        )
        self.assertEqual(len(result.citations), 1)
        cited_chunk = next(
            chunk
            for chunk in pipeline.index.chunks
            if chunk.page == result.citations[0].page
        )
        self.assertIn(result.citations[0].quote, cited_chunk.content)
        self.assertIn(result.citations[0].page, result.sent_pages)

    def test_sanitize_drops_invented_page_numbers(self):
        text = "The answer is 4 credits [1] (p. 99). It is on page 42."
        cleaned = _sanitize_answer(text, {42})
        self.assertNotIn("99", cleaned)
        self.assertIn("42", cleaned)
        self.assertNotIn("[1]", cleaned)

    def test_quote_selection_prefers_the_sentence_with_the_answer_terms(self):
        content = (
            "CO-PO mapping table. A value of 3 means strongly mapped; "
            "a dash means not mapped. CO2: PO1=3, PO2=3. CO4: PO1=3, PO2=3."
        )
        quote = _select_quote(
            content,
            "Which course outcomes map to PO2?",
            "CO2 and CO4 map to PO2 with a value of 3.",
        )
        self.assertIn("CO2", quote)
        self.assertIn("PO2", quote)

    def test_unsupported_marker_falls_back_to_a_supporting_chunk(self):
        chunks = [
            make_chunk("c1", 42, "Discrete Structures carries 4 credits."),
            make_chunk("c2", 43, "The total number of periods is 60."),
        ]
        citations = _build_citations(
            "Discrete Structures carries 4 credits [2].",
            chunks,
            "How many credits does Discrete Structures carry?",
        )
        self.assertEqual(citations[0].page, 42)


class ApiTests(unittest.TestCase):
    def test_answer_contract_and_history_validation(self):
        from main import app

        class FakeRag:
            def __init__(self):
                self.calls = []

            async def answer(self, question, history, use_cache=True):
                self.calls.append((question, history))
                return RagResult(
                    answer="Discrete Structures carries 4 credits.",
                    found=True,
                    citations=[
                        Citation(
                            source="AI-DS Syllabus R2024 (digital PDF)",
                            page=42,
                            quote="credits 4",
                        )
                    ],
                    provider="fake",
                    latency_ms=12,
                    gate_score=-0.5,
                    sent_ids=["digital-p042-06"],
                )

        fake = FakeRag()
        with TestClient(app) as client:
            app.state.rag = fake
            response = client.post(
                "/answer",
                json={
                    "question": "How many credits does Discrete Structures carry?",
                    "history": [],
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(
                set(response.json()), {"answer", "found", "citations"}
            )
            self.assertEqual(response.json()["found"], True)
            self.assertEqual(response.json()["citations"][0]["page"], 42)
            self.assertEqual(
                set(response.json()["citations"][0]), {"source", "page", "quote"}
            )
            self.assertEqual(response.headers["X-Provider"], "fake")
            self.assertEqual(
                fake.calls[0][0],
                "How many credits does Discrete Structures carry?",
            )

            bad_blank = client.post("/answer", json={"question": "   ", "history": []})
            self.assertEqual(bad_blank.status_code, 422)
            bad_extra = client.post(
                "/answer",
                json={"question": "hi", "history": [], "top_k": 20},
            )
            self.assertEqual(bad_extra.status_code, 422)
            bad_role = client.post(
                "/answer",
                json={
                    "question": "hi",
                    "history": [{"role": "system", "content": "x"}],
                },
            )
            self.assertEqual(bad_role.status_code, 422)

    def test_answer_returns_503_when_the_index_is_not_loaded(self):
        from main import app

        with TestClient(app) as client:
            app.state.rag = None
            response = client.post(
                "/answer", json={"question": "What is the hostel fee?", "history": []}
            )
            self.assertEqual(response.status_code, 503)
            self.assertIn("RAG index", response.json()["detail"])

    def test_health_reports_rag_status(self):
        from main import app

        with TestClient(app) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code, 200)
            self.assertIn("rag", response.json())
            self.assertIn("gate_threshold", response.json()["rag"])

    def test_playground_exposes_syllabus_qa_tab(self):
        from main import app

        with TestClient(app) as client:
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn("Syllabus Q&amp;A", page.text)
            self.assertIn('id="answerView"', page.text)
            app_js = client.get("/static/app.js")
            self.assertEqual(app_js.status_code, 200)
            self.assertIn('apiPath("/answer")', app_js.text)


class IngestRoutingAndQualityTests(unittest.TestCase):
    @staticmethod
    def _load_ingest():
        import importlib.util

        path = Path(__file__).resolve().parent.parent / "scripts" / "ingest.py"
        spec = importlib.util.spec_from_file_location("lab2_ingest", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_classify_page_route_handles_tables_scans_and_text(self):
        ingest = self._load_ingest()

        self.assertEqual(ingest.classify_page_route(343, 2, 13), "table_only")
        self.assertEqual(ingest.classify_page_route(274, 1, 210), "table_and_text")
        self.assertEqual(ingest.classify_page_route(0, 0, 0), "scan")
        self.assertEqual(ingest.classify_page_route(12, 0, 12), "scan")
        self.assertEqual(ingest.classify_page_route(208, 0, 208), "text")

    def test_quality_check_flags_numeric_or_short_titles_without_hiding(self):
        ingest = self._load_ingest()

        sample = [
            {"id": "c1", "section": "5", "content": "Course content"},
            {
                "id": "c2",
                "section": "Matrices and Calculus > Module 2: 5",
                "content": "Limits and continuity",
            },
            {"id": "c3", "section": "AI", "content": "Short title"},
            {
                "id": "c4",
                "section": "Discrete Structures (24BSMA201) > Module 1: Logics",
                "content": "Basic connectives",
            },
        ]
        flagged = ingest.check_chunk_quality(sample)
        self.assertEqual(flagged, ["c1", "c2", "c3"])
        self.assertEqual(len(sample), 4)
        for idx in (0, 1, 2):
            self.assertEqual(sample[idx]["quality_status"], ingest.QUALITY_CHECK_MARKER)
        self.assertNotIn("quality_status", sample[3])


class SecurityHardeningTests(unittest.TestCase):
    def test_security_headers_and_csp_on_root_and_docs(self):
        from main import app

        with TestClient(app) as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertEqual(home.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(home.headers.get("X-Frame-Options"), "DENY")
            self.assertIn("Content-Security-Policy", home.headers)
            self.assertIn("script-src 'self'", home.headers["Content-Security-Policy"])

            docs = client.get("/docs")
            self.assertEqual(docs.status_code, 200)
            self.assertEqual(docs.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertNotIn("Content-Security-Policy", docs.headers)

    def test_rate_limiter_enforces_429_and_keeps_delete_cache_open(self):
        from llm_service.ratelimit import RateLimiter
        from main import app

        class FakeRag:
            async def answer(self, question, history, use_cache=True):
                return RagResult(answer="ok", found=True, citations=[])

        with TestClient(app) as client:
            app.state.rag = FakeRag()
            app.state.rate_limiter = RateLimiter(max_requests=2, window_s=60.0)
            first = client.post(
                "/answer", json={"question": "q1", "history": []}
            )
            second = client.post(
                "/answer", json={"question": "q2", "history": []}
            )
            third = client.post(
                "/answer", json={"question": "q3", "history": []}
            )
            self.assertEqual(first.status_code, 200)
            self.assertEqual(second.status_code, 200)
            self.assertEqual(third.status_code, 429)
            self.assertIn("Retry-After", third.headers)

            # Finding #1 intentionally kept unauthenticated/unthrottled.
            cleared = client.delete("/cache")
            self.assertEqual(cleared.status_code, 200)

    def test_error_scrubber_and_hidden_502_details(self):
        from llm_service.providers import sanitize_error_text
        from llm_service.router import AllProvidersFailed, Attempt
        from main import app

        scrubbed = sanitize_error_text(
            "POST https://example.com?key=SECRET123 Authorization: Bearer tok_abc"
        )
        self.assertNotIn("SECRET123", scrubbed)
        self.assertNotIn("tok_abc", scrubbed)
        self.assertIn("key=***", scrubbed)
        self.assertIn("Bearer ***", scrubbed)

        class FailingRouter:
            available = True

            async def extract(self, text, use_cache=True):
                raise AllProvidersFailed([Attempt("gemini", "org_internal_secret")])

        with TestClient(app) as client:
            app.state.router = FailingRouter()
            app.state.settings = replace(app.state.settings, expose_error_details=False)
            res = client.post("/extract", json={"text": "Rahul paid 500"})
            self.assertEqual(res.status_code, 502)
            self.assertNotIn("org_internal_secret", res.text)
            self.assertNotIn("attempts", res.json()["detail"])


if __name__ == "__main__":
    unittest.main()
