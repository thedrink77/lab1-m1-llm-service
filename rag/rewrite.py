"""Turn a follow-up question into a standalone retrieval query."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Sequence

from llm_service.providers import ProviderUsage
from llm_service.router import AllProvidersFailed, LLMRouter

from .config import RAGSettings

logger = logging.getLogger("rag.rewrite")

REWRITE_SYSTEM_PROMPT = (
    "You rewrite follow-up questions for a syllabus search engine. "
    "Use the conversation only to resolve pronouns, omitted subjects and "
    "ellipsis. Return one standalone question and nothing else. "
    "Never answer the question. Never add facts that are not in the "
    "conversation. Keep course codes, module numbers and numbers exactly."
)


@dataclass
class RewriteResult:
    text: str
    rewritten: bool
    provider: str = ""
    latency_ms: int = 0
    usage: ProviderUsage = ProviderUsage()


def _clean_rewrite(raw: str, fallback: str) -> str:
    text = raw.strip()
    text = re.sub(
        r"^(standalone\s+question|rewritten\s+question|question)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = text.strip().strip('"').strip("'").strip()
    text = text.splitlines()[0].strip() if text else ""
    text = re.sub(r"\s+", " ", text)
    if not text or len(text) > 400:
        return fallback
    if re.search(r"\b(i don't know|could not find|not in the document)\b", text, re.I):
        return fallback
    return text


def _history_text(history: Sequence[dict[str, str]], limit: int) -> str:
    lines: list[str] = []
    for message in list(history)[-limit:]:
        role = str(message.get("role", "")).strip().lower()
        content = re.sub(r"\s+", " ", str(message.get("content", ""))).strip()
        if role not in {"user", "assistant"} or not content:
            continue
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {content[:1200]}")
    return "\n".join(lines)


async def rewrite_question(
    router: LLMRouter,
    settings: RAGSettings,
    question: str,
    history: Sequence[dict[str, str]],
) -> RewriteResult:
    if not history:
        return RewriteResult(text=question, rewritten=False)
    history_block = _history_text(history, settings.max_history_messages)
    if not history_block:
        return RewriteResult(text=question, rewritten=False)

    messages = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Conversation:\n"
                f"{history_block}\n\n"
                f"Latest question: {question}\n\n"
                "Standalone question:"
            ),
        },
    ]
    try:
        result = await router.complete_messages(
            messages,
            max_tokens=settings.rewrite_max_tokens,
            temperature=0.0,
        )
    except AllProvidersFailed as exc:
        logger.warning("follow-up rewrite failed; using original question: %s", exc)
        return RewriteResult(text=question, rewritten=False)

    cleaned = _clean_rewrite(result.text, question)
    return RewriteResult(
        text=cleaned,
        rewritten=cleaned != question,
        provider=result.provider,
        latency_ms=result.latency_ms,
        usage=result.usage,
    )
