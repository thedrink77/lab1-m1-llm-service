"""Measure per-provider latency for the README table.

Usage:
    python scripts/measure_latency.py --runs 3

The script talks to each provider directly (not through the fallback router) so
the table shows the real cost of Gemini, Groq and NVIDIA separately.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_service.config import get_settings  # noqa: E402
from llm_service.providers import USER_AGENT, stream_provider  # noqa: E402

DEFAULT_PROMPT = "In one short sentence, explain what an API is."
SYSTEM_PROMPT = "You are a helpful assistant. Answer in one short sentence."


async def measure_once(
    client: httpx.AsyncClient,
    provider,
    prompt: str,
    max_tokens: int,
) -> dict[str, object]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    started = time.perf_counter()
    first_token_at: float | None = None
    chunks: list[str] = []
    try:
        async for chunk in stream_provider(
            client, provider, messages, max_tokens=max_tokens
        ):
            if chunk.strip() and first_token_at is None:
                first_token_at = time.perf_counter() - started
            chunks.append(chunk)
        total = time.perf_counter() - started
        text = "".join(chunks).strip()
        if not text:
            return {
                "ok": False,
                "error": "empty response",
                "ttft": first_token_at,
                "total": total,
            }
        return {
            "ok": True,
            "error": None,
            "ttft": first_token_at if first_token_at is not None else total,
            "total": total,
            "sample": " ".join(text.split())[:120],
        }
    except Exception as exc:  # noqa: BLE001 - this is a diagnostic script
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "ttft": None,
            "total": time.perf_counter() - started,
        }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3, help="runs per provider")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=ROOT / "reports" / "latency.json",
        help="where to save raw measurements",
    )
    args = parser.parse_args()

    settings = get_settings()
    providers = [provider for provider in settings.providers if provider.configured]
    if not providers:
        print("No configured providers. Fill in .env first.")
        return 1

    results: dict[str, dict[str, object]] = {}
    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(120.0, connect=15.0),
    ) as client:
        for provider in providers:
            print(
                f"Measuring {provider.name} ({provider.model}), {args.runs} run(s)...",
                file=sys.stderr,
            )
            runs = []
            for index in range(max(1, args.runs)):
                run = await measure_once(client, provider, args.prompt, args.max_tokens)
                runs.append(run)
                status = "ok" if run["ok"] else f"ERROR: {run['error']}"
                print(f"  run {index + 1}: {status}", file=sys.stderr)
                if index + 1 < args.runs:
                    await asyncio.sleep(0.75)

            ok_runs = [run for run in runs if run["ok"]]
            if ok_runs:
                ttft = statistics.median(float(run["ttft"]) for run in ok_runs)
                total = statistics.median(float(run["total"]) for run in ok_runs)
                results[provider.name] = {
                    "provider": provider.name,
                    "label": provider.label,
                    "model": provider.model,
                    "runs": len(runs),
                    "ok_runs": len(ok_runs),
                    "ttft_median_s": round(ttft, 3),
                    "total_median_s": round(total, 3),
                    "sample": ok_runs[0].get("sample", ""),
                    "errors": [run["error"] for run in runs if not run["ok"]],
                }
            else:
                results[provider.name] = {
                    "provider": provider.name,
                    "label": provider.label,
                    "model": provider.model,
                    "runs": len(runs),
                    "ok_runs": 0,
                    "ttft_median_s": None,
                    "total_median_s": None,
                    "sample": "",
                    "errors": [run["error"] for run in runs],
                }

    print("\n| Provider | Model | First token (s) | Total (s) | Successful runs |")
    print("| --- | --- | ---: | ---: | ---: |")
    for provider in providers:
        result = results[provider.name]
        if result["ok_runs"]:
            ttft = f"{result['ttft_median_s']:.2f}"
            total = f"{result['total_median_s']:.2f}"
        else:
            ttft = "n/a"
            total = "n/a"
        print(
            f"| {provider.label} | `{provider.model}` | {ttft} | {total} | "
            f"{result['ok_runs']}/{result['runs']} |"
        )

    print("\nRaw results:")
    for name, result in results.items():
        print(f"- {name}: {json.dumps(result, ensure_ascii=False)}")

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(
            {
                "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "prompt": args.prompt,
                "runs_per_provider": args.runs,
                "max_tokens": args.max_tokens,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved raw measurements to {args.json_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
