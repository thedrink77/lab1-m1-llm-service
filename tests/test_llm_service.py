from __future__ import annotations

import unittest
from datetime import date
from unittest.mock import patch

from fastapi.testclient import TestClient

from llm_service.cache import TTLCache
from llm_service.config import ProviderConfig
from llm_service.extraction import parse_extraction
from llm_service.providers import ProviderError
from llm_service.router import (
    AllProvidersFailed,
    DoneEvent,
    ErrorEvent,
    LLMRouter,
    MetaEvent,
    TokenEvent,
)


def make_provider(name: str) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        label=name.title(),
        model=f"{name}-model",
        api_key="test-key",
        base_url="https://example.invalid/v1",
    )


async def fake_stream(client, provider, messages, **kwargs):
    if provider.name == "primary":
        raise ProviderError(provider.name, "simulated outage")
    yield "Hello "
    yield "from "
    yield "backup!"


async def fake_complete(client, provider, messages, **kwargs):
    if provider.name == "primary":
        raise ProviderError(provider.name, "simulated outage")
    user_message = messages[-1]["content"]
    if "<text>" in user_message:
        return '{"name":"Rahul","amount":"500 rupees","date":"3 Dec"}'
    return "A complete answer."


class CacheTests(unittest.TestCase):
    def test_hit_miss_and_expiry(self):
        cache = TTLCache(ttl_s=10, max_entries=2)
        cache.set("k", "value", "gemini")
        self.assertEqual(cache.get("k").value, "value")
        self.assertEqual(cache.hits, 1)

        cache.set("a", "A", "gemini")
        cache.set("b", "B", "gemini")
        self.assertEqual(len(cache._data), 2)
        self.assertIsNone(cache.get("k"))

        with patch(
            "llm_service.cache.time.monotonic",
            side_effect=[100.0, 105.0, 200.0],
        ):
            cache.set("expiring", "soon", "groq")
            self.assertEqual(cache.get("expiring").value, "soon")
            self.assertIsNone(cache.get("expiring"))

    def test_disabled_cache(self):
        cache = TTLCache(ttl_s=0, max_entries=10)
        cache.set("k", "value", "gemini")
        self.assertIsNone(cache.get("k"))
        self.assertEqual(cache.stats()["entries"], 0)


class ExtractionParserTests(unittest.TestCase):
    def test_fenced_json_with_string_amount(self):
        raw = (
            "```json\n"
            '{"customer": "Rahul", "amount": "1,450.50 INR", "date": "3 Dec"}\n'
            "```"
        )
        result = parse_extraction(raw)
        self.assertEqual(result["name"], "Rahul")
        self.assertEqual(result["amount"], 1450.5)
        self.assertEqual(result["date"], f"{date.today().year}-12-03")

    def test_prose_before_json(self):
        raw = 'Here you go: {"name":"Priya Nair","amount":500,"date":"2025-03-07"}'
        result = parse_extraction(raw)
        self.assertEqual(result["name"], "Priya Nair")
        self.assertEqual(result["amount"], 500)
        self.assertEqual(result["date"], "2025-03-07")
        self.assertEqual(
            result["payments"],
            [{"name": "Priya Nair", "amount": 500, "date": "2025-03-07"}],
        )
        self.assertEqual(result["warnings"], [])

    def test_invalid_json(self):
        self.assertIsNone(parse_extraction("not json at all"))

    def test_multiple_payments(self):
        raw = (
            '{"payments": ['
            '{"name": "Priya", "amount": 300, "date": "2026-12-09"},'
            '{"name": "Arun", "amount": 300, "date": "2026-12-09"}'
            "]}"
        )
        result = parse_extraction(raw)
        self.assertEqual(len(result["payments"]), 2)
        self.assertEqual(result["name"], "Priya")
        self.assertEqual(result["payments"][1]["name"], "Arun")
        self.assertEqual(result["amount"], 300)

    def test_impossible_date_is_null_with_warning(self):
        result = parse_extraction(
            '{"name":"Rahul","amount":500,"date":"30 February 2026"}'
        )
        self.assertIsNone(result["date"])
        self.assertIsNone(result["payments"][0]["date"])
        self.assertTrue(
            any("not a real calendar date" in item for item in result["warnings"])
        )

    def test_festival_date_is_not_invented(self):
        result = parse_extraction(
            '{"name":"Karthik","amount":"five hundred","date":"Diwali"}'
        )
        self.assertEqual(result["amount"], 500)
        self.assertIsNone(result["date"])
        self.assertTrue(
            any("cannot be resolved" in item for item in result["warnings"])
        )

    def test_all_missing_values_is_a_valid_answer(self):
        result = parse_extraction('{"name": null, "amount": null, "date": null}')
        self.assertIsNotNone(result)
        self.assertIsNone(result["name"])
        self.assertIsNone(result["amount"])
        self.assertIsNone(result["date"])
        self.assertEqual(len(result["payments"]), 1)

    def test_relative_date_uses_supplied_today(self):
        result = parse_extraction(
            '{"name":"Priya","amount":300,"date":"yesterday"}',
            today=date(2026, 12, 10),
        )
        self.assertEqual(result["date"], "2026-12-09")

    def test_two_digit_year_is_read_as_2026(self):
        result = parse_extraction(
            '{"name":"Meena","amount":"₹1,50,000","date":"07/08/26"}'
        )
        self.assertEqual(result["amount"], 150000)
        self.assertEqual(result["date"], "2026-08-07")
        self.assertTrue(any("DD/MM/YY" in item for item in result["warnings"]))


class RouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_falls_back_and_caches(self):
        cache = TTLCache(ttl_s=60, max_entries=10)
        router = LLMRouter(
            [make_provider("primary"), make_provider("backup")],
            cache,
            client=None,
            system_prompt="be useful",
            cache_replay_delay_s=0,
            stream_fn=fake_stream,
            complete_fn=fake_complete,
        )

        events = [event async for event in router.stream_chat("Hello")]
        self.assertIsInstance(events[0], MetaEvent)
        self.assertEqual(events[0].provider, "backup")
        self.assertEqual(events[0].attempts[0].provider, "primary")
        tokens = "".join(
            event.token for event in events if isinstance(event, TokenEvent)
        )
        self.assertEqual(tokens, "Hello from backup!")
        done = next(event for event in events if isinstance(event, DoneEvent))
        self.assertEqual(done.provider, "backup")

        second = [event async for event in router.stream_chat("  hello  ")]
        self.assertTrue(second[0].cached)
        self.assertEqual(
            "".join(event.token for event in second if isinstance(event, TokenEvent)),
            "Hello from backup!",
        )

    async def test_stream_reports_all_failures(self):
        async def always_fails(client, provider, messages, **kwargs):
            raise ProviderError(provider.name, "down")
            yield ""  # pragma: no cover

        router = LLMRouter(
            [make_provider("primary"), make_provider("backup")],
            TTLCache(),
            client=None,
            system_prompt="",
            cache_replay_delay_s=0,
            stream_fn=always_fails,
            complete_fn=fake_complete,
        )
        events = [event async for event in router.stream_chat("Hello")]
        self.assertEqual(len(events), 1)
        self.assertIsInstance(events[0], ErrorEvent)
        self.assertEqual(len(events[0].attempts), 2)

    async def test_complete_falls_back_and_uses_cache(self):
        cache = TTLCache(ttl_s=60)
        router = LLMRouter(
            [make_provider("primary"), make_provider("backup")],
            cache,
            client=None,
            system_prompt="",
            cache_replay_delay_s=0,
            stream_fn=fake_stream,
            complete_fn=fake_complete,
        )
        first = await router.complete_chat("Hi")
        self.assertEqual(first.text, "A complete answer.")
        self.assertEqual(first.provider, "backup")
        self.assertFalse(first.cached)

        second = await router.complete_chat("hi")
        self.assertTrue(second.cached)
        self.assertEqual(second.latency_ms, 0)

    async def test_extract_falls_back_on_bad_json(self):
        calls = {"count": 0}

        async def flaky_complete(client, provider, messages, **kwargs):
            calls["count"] += 1
            if provider.name == "primary":
                return "Sorry, I cannot do that."
            return '{"name":"Rahul","amount":"500 rupees","date":"3 Dec"}'

        router = LLMRouter(
            [make_provider("primary"), make_provider("backup")],
            TTLCache(ttl_s=60),
            client=None,
            system_prompt="",
            cache_replay_delay_s=0,
            stream_fn=fake_stream,
            complete_fn=flaky_complete,
        )
        result = await router.extract("Rahul paid 500 rupees on 3 Dec")
        self.assertEqual(result.provider, "backup")
        self.assertEqual(result.data["name"], "Rahul")
        self.assertEqual(result.data["amount"], 500)
        self.assertEqual(result.data["date"], f"{date.today().year}-12-03")

        cached = await router.extract("Rahul paid 500 rupees on 3 Dec")
        self.assertTrue(cached.cached)
        self.assertEqual(calls["count"], 2)

    async def test_extract_raises_when_everything_fails(self):
        async def bad_complete(client, provider, messages, **kwargs):
            raise ProviderError(provider.name, "down")

        router = LLMRouter(
            [make_provider("primary")],
            TTLCache(),
            client=None,
            system_prompt="",
            cache_replay_delay_s=0,
            stream_fn=fake_stream,
            complete_fn=bad_complete,
        )
        with self.assertRaises(AllProvidersFailed):
            await router.extract("nobody paid anything")

    async def test_extract_accepts_all_null_result(self):
        async def null_complete(client, provider, messages, **kwargs):
            return '{"name": null, "amount": null, "date": null}'

        router = LLMRouter(
            [make_provider("backup")],
            TTLCache(ttl_s=60),
            client=None,
            system_prompt="",
            cache_replay_delay_s=0,
            stream_fn=fake_stream,
            complete_fn=null_complete,
        )
        result = await router.extract("someone paid something")
        self.assertIsNone(result.data["name"])
        self.assertIsNone(result.data["amount"])
        self.assertIsNone(result.data["date"])
        self.assertEqual(result.attempts, [])


class ApiTests(unittest.TestCase):
    def test_browser_ui_and_assets_are_served(self):
        from main import app

        with TestClient(app) as client:
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn("text/html", page.headers["content-type"])
            self.assertIn("Ask the model anything", page.text)

            for asset, content_type in (
                ("/static/styles.css", "text/css"),
                ("/static/app.js", "javascript"),
                ("/static/favicon.svg", "image/svg+xml"),
            ):
                response = client.get(asset)
                self.assertEqual(response.status_code, 200, asset)
                self.assertIn(content_type, response.headers["content-type"], asset)

    def test_chat_and_extract_endpoints_with_fake_router(self):
        from main import app

        fake_router = LLMRouter(
            [make_provider("backup")],
            TTLCache(ttl_s=60),
            client=None,
            system_prompt="",
            cache_replay_delay_s=0,
            stream_fn=fake_stream,
            complete_fn=fake_complete,
        )

        with TestClient(app) as client:
            app.state.router = fake_router

            response = client.post("/chat", json={"message": "Hello", "stream": False})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["answer"], "A complete answer.")
            self.assertEqual(response.headers["X-Provider"], "backup")

            with client.stream(
                "POST", "/chat", json={"message": "Hello again"}
            ) as stream:
                body = "".join(stream.iter_text())
            self.assertIn("event: token", body)
            self.assertIn('"token": "Hello "', body)
            self.assertIn("event: done", body)

            extract = client.post(
                "/extract", json={"text": "Rahul paid 500 rupees on 3 Dec"}
            )
            self.assertEqual(extract.status_code, 200)
            self.assertEqual(extract.json()["name"], "Rahul")
            self.assertEqual(extract.json()["amount"], 500)
            self.assertEqual(len(extract.json()["payments"]), 1)
            self.assertIn("warnings", extract.json())

            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertIn("fallback_order", health.json())


if __name__ == "__main__":
    unittest.main()
