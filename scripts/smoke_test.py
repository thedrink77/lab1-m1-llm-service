"""Smoke-test a running local LLM service.

Start the server first:
    uvicorn main:app --reload

Then run:
    python scripts/smoke_test.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid

import httpx


def _check(condition: bool, label: str, detail: str = "") -> None:
    status = "ok" if condition else "FAIL"
    print(f"[{status}] {label}" + (f" -> {detail}" if detail else ""))
    if not condition:
        raise AssertionError(label)


async def _collect_sse(response: httpx.Response) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    event_name = "message"
    async for line in response.aiter_lines():
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            raw = line.split(":", 1)[1].strip()
            try:
                payload = json.loads(raw)
            except ValueError:
                continue
            events.append((event_name, payload))
    return events


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="where uvicorn is listening",
    )
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    print(f"LLM service smoke test: {base}")
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=5.0)
        ) as client:
            health = await client.get(f"{base}/health")
            health.raise_for_status()
            health_data = health.json()
            configured = [
                provider["name"]
                for provider in health_data.get("providers", [])
                if provider.get("configured")
            ]
            _check(
                bool(configured),
                "GET /health",
                f"fallback={health_data.get('fallback_order')} configured={configured}",
            )

            page = await client.get(f"{base}/")
            page.raise_for_status()
            _check(
                "Ask the model anything" in page.text
                and "text/html" in page.headers.get("content-type", ""),
                "GET / (browser UI)",
                f"{len(page.text):,} bytes of HTML",
            )

            extraction = await client.post(
                f"{base}/extract",
                json={"text": "Rahul paid 500 rupees on 3 Dec"},
            )
            extraction.raise_for_status()
            extracted = extraction.json()
            payments = extracted.get("payments")
            _check(
                extracted.get("name") == "Rahul"
                and extracted.get("amount") == 500
                and isinstance(payments, list)
                and payments[:1]
                and payments[0].get("name") == "Rahul",
                "POST /extract",
                f"{extracted} provider={extraction.headers.get('X-Provider')} "
                f"cache={extraction.headers.get('X-Cache')}",
            )

            answer = await client.post(
                f"{base}/answer",
                json={
                    "question": "How many credits does Discrete Structures carry?",
                    "history": [],
                },
            )
            answer.raise_for_status()
            answer_data = answer.json()
            citations = answer_data.get("citations") or []
            _check(
                answer_data.get("found") is True
                and bool(citations)
                and citations[0].get("page") in {3, 42},
                "POST /answer (answerable)",
                f"citations={len(citations)} "
                f"gate={answer.headers.get('X-Gate-Score')} "
                f"provider={answer.headers.get('X-Provider')}",
            )

            unknown = await client.post(
                f"{base}/answer",
                json={"question": "What is the hostel fee?", "history": []},
            )
            unknown.raise_for_status()
            unknown_data = unknown.json()
            _check(
                unknown_data.get("found") is False
                and unknown_data.get("citations") == [],
                "POST /answer (IDK gate)",
                f"answer={unknown_data.get('answer')!r} "
                f"gate={unknown.headers.get('X-Gate-Score')}",
            )

            marker = uuid.uuid4().hex[:8]
            message = f"Reply with the single word OK. Smoke test {marker}."
            chat = await client.post(
                f"{base}/chat",
                json={"message": message, "stream": False},
            )
            chat.raise_for_status()
            chat_data = chat.json()
            _check(
                bool(chat_data.get("answer"))
                and chat_data.get("provider") in configured,
                "POST /chat (JSON)",
                f"provider={chat_data.get('provider')} "
                f"cached={chat_data.get('cached')} "
                f"latency={chat_data.get('latency_ms')}ms",
            )

            async with client.stream(
                "POST",
                f"{base}/chat",
                json={"message": f"Say hello. Smoke test {marker}."},
            ) as stream:
                stream.raise_for_status()
                events = await _collect_sse(stream)
            meta = next((data for name, data in events if name == "meta"), None)
            done = next((data for name, data in events if name == "done"), None)
            tokens = [data["token"] for name, data in events if name == "token"]
            _check(
                meta is not None and done is not None and bool(tokens),
                "POST /chat (SSE)",
                f"provider={meta and meta.get('provider')} "
                f"events={len(events)} words={len(tokens)}",
            )

            cached = await client.post(
                f"{base}/chat",
                json={"message": message, "stream": False},
            )
            cached.raise_for_status()
            cached_data = cached.json()
            _check(
                cached_data.get("cached") is True,
                "cache hit",
                f"provider={cached_data.get('provider')} "
                f"latency={cached_data.get('latency_ms')}ms",
            )
    except httpx.ConnectError:
        print(f"\nCould not connect to {base}. Is uvicorn running?", file=sys.stderr)
        return 1
    except httpx.HTTPError as exc:
        print(f"\nHTTP error: {exc}", file=sys.stderr)
        return 1
    except AssertionError:
        return 1

    print("\nAll smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
