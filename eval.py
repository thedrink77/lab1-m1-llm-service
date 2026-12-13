"""Evaluate the Lab 2 document-QA pipeline against the committed golden set.

The baseline is BM25 top-5 plus the same answer model, with no query rewrite,
reranker or confidence gate.  The improved pipeline is the full
rewrite -> BM25 + vector -> RRF -> NVIDIA rerank -> gate -> answer path used by
``POST /answer``.

Usage
-----
    python eval.py --n 10 --min-score 0.70
    python eval.py --n 30 --min-score 0.70 --json-out reports/eval_results.json

Exit codes: 0 = improved score >= min-score, 1 = below threshold, 2 = setup
problem (missing index or API keys).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import httpx

from llm_service.cache import TTLCache
from llm_service.config import get_settings
from llm_service.providers import USER_AGENT
from llm_service.router import LLMRouter
from rag.baseline import BaselinePipeline
from rag.config import IDK_ANSWER, get_rag_settings
from rag.index import RagIndex
from rag.pipeline import Citation, RAGPipeline, RagResult

ROOT = Path(__file__).resolve().parent
DEFAULT_GOLDEN = ROOT / "golden.json"
DEFAULT_JSON_OUT = ROOT / "reports" / "eval_results.json"
TYPE_ORDER = ("text", "table", "scan", "unanswerable")


def _normalise(text: str) -> str:
    return " ".join((text or "").lower().split())


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(float(value), digits)


def load_golden(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    questions = payload.get("questions")
    if not isinstance(questions, list):
        raise ValueError(f"{path} does not contain a questions list")
    seen: set[str] = set()
    for item in questions:
        for key in ("id", "type", "question", "answerable"):
            if key not in item:
                raise ValueError(f"golden item is missing {key!r}: {item}")
        if item["type"] not in TYPE_ORDER:
            raise ValueError(f"unknown type {item['type']!r} in {item['id']}")
        if item["id"] in seen:
            raise ValueError(f"duplicate golden id {item['id']!r}")
        seen.add(item["id"])
    return questions


def stratified_sample(
    items: Sequence[dict[str, Any]], n: int
) -> list[dict[str, Any]]:
    """Pick a deterministic, proportional sample across the four types."""

    if n >= len(items):
        return list(items)
    groups: dict[str, list[dict[str, Any]]] = {
        kind: [item for item in items if item["type"] == kind]
        for kind in TYPE_ORDER
    }
    active = [kind for kind in TYPE_ORDER if groups[kind]]
    exact = {kind: n * len(groups[kind]) / len(items) for kind in active}
    quotas = {kind: math.floor(exact[kind]) for kind in active}
    remainder = n - sum(quotas.values())
    ranked = sorted(active, key=lambda kind: exact[kind] - quotas[kind], reverse=True)
    for kind in ranked[:remainder]:
        quotas[kind] += 1

    selected: list[dict[str, Any]] = []
    for kind in TYPE_ORDER:
        group = groups[kind]
        quota = min(quotas.get(kind, 0), len(group))
        if quota <= 0:
            continue
        if quota == len(group):
            selected.extend(group)
            continue
        if quota == 1:
            indices = [len(group) // 2]
        else:
            indices = [
                round(index * (len(group) - 1) / (quota - 1))
                for index in range(quota)
            ]
        selected.extend(group[index] for index in dict.fromkeys(indices))
    return selected


def _group_match(answer: str, groups: Sequence[Sequence[str]]) -> bool:
    text = _normalise(answer)
    return all(
        any(_normalise(alternative) in text for alternative in group)
        for group in groups
    )


def _quote_is_verbatim(citation: Citation, index: RagIndex) -> bool:
    if not citation.quote.strip():
        return False
    for chunk in index.chunks:
        if chunk.page == citation.page and citation.quote in chunk.content:
            return True
    return False


def _evaluate_result(
    item: dict[str, Any], result: RagResult, index: RagIndex
) -> dict[str, Any]:
    answerable = bool(item["answerable"])
    expected_pages = set(int(page) for page in item.get("expected_pages", []))
    answer_text = result.answer or ""
    groups = item.get("must_contain", []) or []

    if answerable:
        retrieval = (
            1.0
            if any(page in expected_pages for page in result.top_pages)
            else 0.0
        )
        answer_ok = 1.0 if result.found and _group_match(answer_text, groups) else 0.0
        if result.found and result.citations:
            citation_ok = (
                1.0
                if all(
                    citation.page in expected_pages
                    and _quote_is_verbatim(citation, index)
                    for citation in result.citations
                )
                else 0.0
            )
        else:
            citation_ok = 0.0
        idk_ok = None
        false_idk = 0.0 if result.found else 1.0
    else:
        retrieval = None
        answer_ok = None
        citation_ok = None
        idk_ok = (
            1.0
            if (not result.found or _normalise(answer_text) == _normalise(IDK_ANSWER))
            else 0.0
        )
        false_idk = None

    return {
        "id": item["id"],
        "type": item["type"],
        "answerable": answerable,
        "question": item["question"],
        "found": result.found,
        "answer": answer_text,
        "citations": [
            {"source": citation.source, "page": citation.page, "quote": citation.quote}
            for citation in result.citations
        ],
        "expected_pages": sorted(expected_pages),
        "top_pages": result.top_pages,
        "gate_score": _round(result.gate_score),
        "latency_ms": result.latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "rerank_tokens": result.rerank_tokens,
        "retrieval_ok": retrieval,
        "citation_ok": citation_ok,
        "answer_ok": answer_ok,
        "idk_ok": idk_ok,
        "false_idk": false_idk,
        "citation_count": len(result.citations),
        "citation_valid_count": sum(
            1
            for citation in result.citations
            if citation.page in expected_pages
            and _quote_is_verbatim(citation, index)
        )
        if answerable
        else 0,
    }


def _mean(values: Iterable[float | None]) -> float | None:
    usable = [float(value) for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def _aggregate(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    answerable = [item for item in results if item["answerable"]]
    unanswerable = [item for item in results if not item["answerable"]]
    latencies = [float(item["latency_ms"]) for item in results]
    retrieval = _mean(item["retrieval_ok"] for item in answerable)
    answer = _mean(item["answer_ok"] for item in answerable)
    citation = _mean(item["citation_ok"] for item in answerable)
    idk = _mean(item["idk_ok"] for item in unanswerable)
    components = [
        value for value in (retrieval, answer, citation, idk) if value is not None
    ]
    overall = sum(components) / len(components) if components else 0.0
    total_citations = sum(item["citation_count"] for item in results)
    valid_citations = sum(item["citation_valid_count"] for item in results)
    return {
        "questions": len(results),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "retrieval_hit_at_5": _round(retrieval),
        "citation_score": _round(citation),
        "citation_precision": _round(
            valid_citations / total_citations if total_citations else 0.0
        ),
        "answer_accuracy": _round(answer),
        "idk_accuracy": _round(idk),
        "false_idk_rate": _round(
            sum(1 for item in answerable if item["false_idk"]) / len(answerable)
            if answerable
            else 0.0
        ),
        "latency_p50_ms": _round(statistics.median(latencies)),
        "latency_p95_ms": _round(_percentile(latencies, 0.95)),
        "prompt_tokens": sum(int(item["prompt_tokens"]) for item in results),
        "completion_tokens": sum(int(item["completion_tokens"]) for item in results),
        "rerank_tokens": sum(int(item["rerank_tokens"]) for item in results),
        "overall_score": _round(overall),
    }


def _cost(metrics: dict[str, Any], settings) -> float:
    prompt = int(metrics["prompt_tokens"])
    completion = int(metrics["completion_tokens"])
    return (
        prompt / 1_000_000 * settings.cost_input_per_1m
        + completion / 1_000_000 * settings.cost_output_per_1m
    )


def _print_rows(label: str, results: Sequence[dict[str, Any]]) -> None:
    print(f"\n### {label}")
    print(
        "| ID | Type | Found | Top pages | Retrieval | Citation | Answer | IDK | ms |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | ---: |")
    for item in results:
        def mark(value: float | None) -> str:
            if value is None:
                return "-"
            return "PASS" if value else "FAIL"

        print(
            f"| {item['id']} | {item['type']} | {item['found']} | "
            f"{','.join(str(page) for page in item['top_pages']) or '-'} | "
            f"{mark(item['retrieval_ok'])} | {mark(item['citation_ok'])} | "
            f"{mark(item['answer_ok'])} | {mark(item['idk_ok'])} | "
            f"{item['latency_ms']} |"
        )


def _print_summary(
    baseline: dict[str, Any] | None,
    improved: dict[str, Any],
    baseline_cost: float | None,
    improved_cost: float,
) -> None:
    rows = [
        ("Questions", "questions", ""),
        ("Retrieval hit@5", "retrieval_hit_at_5", ""),
        ("Citation score", "citation_score", ""),
        ("Citation precision", "citation_precision", ""),
        ("Answer accuracy", "answer_accuracy", ""),
        ("IDK accuracy", "idk_accuracy", ""),
        ("False IDK rate", "false_idk_rate", ""),
        ("Latency p50 (ms)", "latency_p50_ms", ""),
        ("Latency p95 (ms)", "latency_p95_ms", ""),
        ("Prompt tokens", "prompt_tokens", ""),
        ("Completion tokens", "completion_tokens", ""),
        ("Rerank tokens", "rerank_tokens", ""),
        ("Estimated cost (USD)", None, ""),
        ("Overall score", "overall_score", ""),
    ]
    print("\n### Summary")
    header = "| Metric | Baseline | Improved |"
    print(header)
    print("| --- | ---: | ---: |")
    for label, key, _ in rows:
        if key is None:
            baseline_value = f"${baseline_cost:.6f}" if baseline_cost is not None else "-"
            improved_value = f"${improved_cost:.6f}"
        else:
            baseline_value = (
                str(baseline.get(key, "-")) if baseline is not None else "-"
            )
            improved_value = str(improved.get(key, "-"))
        print(f"| {label} | {baseline_value} | {improved_value} |")


def _result_from_json(payload: dict[str, Any]) -> RagResult:
    citations = [
        Citation(
            source=str(item["source"]),
            page=int(item["page"]),
            quote=str(item["quote"]),
        )
        for item in payload.get("citations", [])
    ]
    return RagResult(
        answer=str(payload.get("answer", "")),
        found=bool(payload.get("found")),
        citations=citations,
        cached=bool(payload.get("cached", False)),
        latency_ms=int(payload.get("latency_ms", 0) or 0),
        gate_score=payload.get("gate_score"),
        top_pages=[int(page) for page in payload.get("top_pages", [])],
        prompt_tokens=int(payload.get("prompt_tokens", 0) or 0),
        completion_tokens=int(payload.get("completion_tokens", 0) or 0),
        rerank_tokens=int(payload.get("rerank_tokens", 0) or 0),
    )


def rescore(path: Path, items: Sequence[dict[str, Any]], settings, args) -> int:
    """Recompute metrics from a saved eval JSON without spending API quota."""

    if not path.exists():
        print(f"Result file not found: {path}", file=sys.stderr)
        return 2
    payload = json.loads(path.read_text(encoding="utf-8"))
    golden_by_id = {item["id"]: item for item in items}
    index = RagIndex.load(settings.index_dir)
    for section in ("baseline", "improved"):
        block = payload.get(section) or {}
        rescored: list[dict[str, Any]] = []
        for result in block.get("results", []):
            golden_item = golden_by_id.get(result.get("id"))
            if golden_item is None:
                print(f"Unknown result id in {path}: {result.get('id')}", file=sys.stderr)
                return 2
            rescored.append(
                _evaluate_result(golden_item, _result_from_json(result), index)
            )
        block["results"] = rescored
        block["metrics"] = _aggregate(rescored)
        block["cost_usd"] = _round(_cost(block["metrics"], settings), 8)
        payload[section] = block

    payload["rescored_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload["settings"]["gate_threshold"] = settings.gate_threshold
    baseline_metrics = payload.get("baseline", {}).get("metrics")
    improved_metrics = payload.get("improved", {}).get("metrics")
    if improved_metrics is None:
        print("No improved metrics found.", file=sys.stderr)
        return 2
    if payload.get("baseline", {}).get("results"):
        _print_rows(
            "Baseline: BM25 top-5, no rerank, no gate",
            payload["baseline"]["results"],
        )
    _print_rows(
        "Improved: rewrite + hybrid RRF + rerank + gate",
        payload["improved"]["results"],
    )
    _print_summary(
        baseline_metrics,
        improved_metrics,
        payload.get("baseline", {}).get("cost_usd"),
        payload.get("improved", {}).get("cost_usd", 0.0),
    )
    out_path = Path(args.json_out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nRescored and wrote {out_path}")
    score = improved_metrics["overall_score"] or 0.0
    passed = score >= args.min_score
    print(
        f"\nCI GATE: {'PASS' if passed else 'FAIL'} "
        f"(improved score {score:.3f} vs minimum {args.min_score:.3f})"
    )
    return 0 if passed else 1


async def run(args: argparse.Namespace) -> int:
    golden_path = Path(args.golden)
    if not golden_path.is_absolute():
        golden_path = ROOT / golden_path
    items = load_golden(golden_path)
    sample = stratified_sample(items, args.n)
    if not sample:
        print("No golden questions selected.", file=sys.stderr)
        return 2

    settings = get_settings()
    if args.rescore:
        rescore_path = Path(args.rescore)
        if not rescore_path.is_absolute():
            rescore_path = ROOT / rescore_path
        return rescore(rescore_path, items, get_rag_settings(), args)
    rag_settings = get_rag_settings()
    missing = [
        name
        for name, provider in (
            ("GEMINI_API_KEY", settings.provider("gemini")),
            ("NVIDIA_API_KEY", settings.provider("nvidia")),
        )
        if provider is None or not provider.api_key
    ]
    if missing:
        print(
            "Missing API key(s): " + ", ".join(missing) + ". Set them in .env or "
            "the environment before running the evaluation.",
            file=sys.stderr,
        )
        return 2
    if not rag_settings.index_dir.exists():
        print(f"RAG index not found: {rag_settings.index_dir}", file=sys.stderr)
        return 2

    gemini = settings.provider("gemini")
    nvidia = settings.provider("nvidia")
    cache = TTLCache(rag_settings.cache_ttl_s, rag_settings.cache_max_entries)
    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(settings.request_timeout_s, connect=15.0),
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
    ) as client:
        router = LLMRouter(
            settings.providers,
            cache,
            client,
            settings.system_prompt,
            cache_replay_delay_s=0.0,
        )
        index = RagIndex.load(rag_settings.index_dir)
        improved_pipeline = RAGPipeline(
            rag_settings,
            index,
            router,
            cache,
            client,
            gemini_api_key=gemini.api_key if gemini else "",
            nvidia_api_key=nvidia.api_key if nvidia else "",
        )
        baseline_pipeline = BaselinePipeline(index, router, client, top_k=5)

        baseline_results: list[dict[str, Any]] = []
        improved_results: list[dict[str, Any]] = []
        for position, item in enumerate(sample, start=1):
            question = item["question"]
            history = item.get("history", []) or []
            print(
                f"[{position}/{len(sample)}] {item['id']} ({item['type']}): "
                f"{question}",
                file=sys.stderr,
            )
            if not args.no_baseline:
                started = time.perf_counter()
                baseline = await baseline_pipeline.answer(question, history)
                baseline_results.append(
                    _evaluate_result(item, baseline, index)
                )
                print(
                    f"    baseline {baseline.latency_ms} ms "
                    f"(wall {int((time.perf_counter() - started) * 1000)} ms)",
                    file=sys.stderr,
                )
            started = time.perf_counter()
            improved = await improved_pipeline.answer(
                question, history, use_cache=False
            )
            improved_results.append(_evaluate_result(item, improved, index))
            print(
                f"    improved {improved.latency_ms} ms "
                f"(wall {int((time.perf_counter() - started) * 1000)} ms)",
                file=sys.stderr,
            )

    baseline_metrics = _aggregate(baseline_results) if baseline_results else None
    improved_metrics = _aggregate(improved_results)
    baseline_cost = _cost(baseline_metrics, rag_settings) if baseline_metrics else None
    improved_cost = _cost(improved_metrics, rag_settings)

    if baseline_results:
        _print_rows("Baseline: BM25 top-5, no rerank, no gate", baseline_results)
    _print_rows("Improved: rewrite + hybrid RRF + rerank + gate", improved_results)
    _print_summary(
        baseline_metrics, improved_metrics, baseline_cost, improved_cost
    )

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "golden": str(golden_path.relative_to(ROOT)),
        "sample_n": len(sample),
        "sample_ids": [item["id"] for item in sample],
        "settings": {
            "embedding_model": rag_settings.embedding_model,
            "rerank_model": rag_settings.rerank_model,
            "gate_threshold": rag_settings.gate_threshold,
            "vector_gate_threshold": rag_settings.vector_gate_threshold,
            "final_top_k": rag_settings.final_top_k,
            "rrf_k": rag_settings.rrf_k,
            "index_chunk_count": len(index.chunks),
        },
        "baseline": {
            "metrics": baseline_metrics,
            "cost_usd": _round(baseline_cost or 0.0, 8),
            "results": baseline_results,
        },
        "improved": {
            "metrics": improved_metrics,
            "cost_usd": _round(improved_cost, 8),
            "results": improved_results,
        },
    }
    out_path = Path(args.json_out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nWrote {out_path}")

    score = improved_metrics["overall_score"] or 0.0
    passed = score >= args.min_score
    print(
        f"\nCI GATE: {'PASS' if passed else 'FAIL'} "
        f"(improved score {score:.3f} vs minimum {args.min_score:.3f})"
    )
    return 0 if passed else 1


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    parser.add_argument(
        "--n",
        type=int,
        default=30,
        help="number of questions to evaluate (deterministic stratified sample)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.70,
        dest="min_score",
        help="exit 1 when the improved overall score is below this value",
    )
    parser.add_argument(
        "--json-out",
        default=str(DEFAULT_JSON_OUT),
        help="where to write the full per-question result JSON",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="skip the BM25-only baseline (useful for quick calibration)",
    )
    parser.add_argument(
        "--rescore",
        default=None,
        help=(
            "recompute metrics from a previously written eval JSON without "
            "calling the models (useful after editing golden.json)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
