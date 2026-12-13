"""Configuration loading for the LLM service.

The project already keeps all provider settings in `.env` (the same file used by
the Node benchmark harness).  This module reads that file directly so the
service has no extra dependency on python-dotenv.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise, helpful AI assistant. "
    "Answer in clear, concise language and follow formatting instructions."
)


@dataclass(frozen=True)
class ProviderConfig:
    """Everything needed to call one LLM provider."""

    name: str
    label: str
    model: str
    api_key: str
    base_url: str
    enabled: bool = True
    timeout_s: float = 60.0
    max_output_tokens: int = 1024
    temperature: float = 0.2
    top_p: float = 0.9
    reasoning_effort: str | None = None
    extra_body: Mapping[str, object] | None = None

    @property
    def configured(self) -> bool:
        return self.enabled and bool(self.api_key)


@dataclass(frozen=True)
class Settings:
    providers: tuple[ProviderConfig, ...]
    provider_order: tuple[str, ...]
    system_prompt: str
    cache_ttl_s: float
    cache_max_entries: int
    cache_replay_delay_s: float
    request_timeout_s: float
    allowed_origins: tuple[str, ...]
    rate_limit_requests: int = 30
    rate_limit_window_s: float = 60.0
    expose_error_details: bool = False

    def provider(self, name: str) -> ProviderConfig | None:
        for provider in self.providers:
            if provider.name == name:
                return provider
        return None


def parse_env_content(content: str) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without external dependencies."""

    parsed: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        parsed[key] = value
    return parsed


def load_env_file(path: Path = ENV_PATH, *, override: bool = False) -> dict[str, str]:
    """Load `.env` values into ``os.environ`` and return the parsed map."""

    if not path.exists():
        return {}
    parsed = parse_env_content(path.read_text(encoding="utf-8"))
    for key, value in parsed.items():
        if override or key not in os.environ:
            os.environ[key] = value
    return parsed


def _read_str(env: Mapping[str, str], key: str, fallback: str) -> str:
    value = env.get(key)
    return value if value not in (None, "") else fallback


def _read_bool(env: Mapping[str, str], key: str, fallback: bool) -> bool:
    value = env.get(key)
    if value is None or value == "":
        return fallback
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _read_float(env: Mapping[str, str], key: str, fallback: float) -> float:
    value = env.get(key)
    if value is None or value == "":
        return fallback
    try:
        return float(value)
    except ValueError:
        return fallback


def _read_int(env: Mapping[str, str], key: str, fallback: int) -> int:
    value = env.get(key)
    if value is None or value == "":
        return fallback
    try:
        return int(float(value))
    except ValueError:
        return fallback


def _build_providers(
    env: Mapping[str, str], default_timeout: float
) -> list[ProviderConfig]:
    gemini = ProviderConfig(
        name="gemini",
        label=_read_str(env, "GEMINI_LABEL", "Gemini AI Studio"),
        model=_read_str(env, "GEMINI_MODEL", "gemini-2.5-flash-lite"),
        api_key=_read_str(env, "GEMINI_API_KEY", ""),
        base_url=_read_str(
            env,
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta",
        ).rstrip("/"),
        enabled=_read_bool(env, "GEMINI_ENABLED", True),
        timeout_s=_read_float(env, "GEMINI_TIMEOUT_SECONDS", default_timeout),
        max_output_tokens=max(64, _read_int(env, "GEMINI_MAX_TOKENS", 1024)),
        temperature=_read_float(env, "GEMINI_TEMPERATURE", 0.2),
        top_p=_read_float(env, "GEMINI_TOP_P", 0.9),
    )

    groq = ProviderConfig(
        name="groq",
        label=_read_str(env, "GROQ_LABEL", "Groq Cloud"),
        model=_read_str(env, "GROQ_MODEL", "openai/gpt-oss-20b"),
        api_key=_read_str(env, "GROQ_API_KEY", ""),
        base_url=_read_str(
            env, "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
        ).rstrip("/"),
        enabled=_read_bool(env, "GROQ_ENABLED", True),
        timeout_s=_read_float(env, "GROQ_TIMEOUT_SECONDS", default_timeout),
        max_output_tokens=max(64, _read_int(env, "GROQ_MAX_TOKENS", 1024)),
        temperature=_read_float(env, "GROQ_TEMPERATURE", 0.2),
        top_p=_read_float(env, "GROQ_TOP_P", 0.9),
        reasoning_effort=_read_str(env, "GROQ_REASONING_EFFORT", "low") or None,
    )

    nvidia_extra_body = None
    if _read_bool(env, "NVIDIA_DISABLE_THINKING", True):
        # Nemotron reasoning models otherwise spend the whole token budget on
        # hidden reasoning, which can leave message.content empty.
        nvidia_extra_body = {"chat_template_kwargs": {"enable_thinking": False}}

    nvidia = ProviderConfig(
        name="nvidia",
        label=_read_str(env, "NVIDIA_LABEL", "NVIDIA NIM"),
        model=_read_str(env, "NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        api_key=_read_str(env, "NVIDIA_API_KEY", ""),
        base_url=_read_str(
            env,
            "NVIDIA_BASE_URL",
            "https://integrate.api.nvidia.com/v1",
        ).rstrip("/"),
        enabled=_read_bool(env, "NVIDIA_ENABLED", True),
        timeout_s=_read_float(env, "NVIDIA_TIMEOUT_SECONDS", default_timeout),
        max_output_tokens=max(64, _read_int(env, "NVIDIA_MAX_TOKENS", 1024)),
        temperature=_read_float(env, "NVIDIA_TEMPERATURE", 0.2),
        top_p=_read_float(env, "NVIDIA_TOP_P", 0.9),
        extra_body=nvidia_extra_body,
    )

    return [gemini, groq, nvidia]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process."""

    load_env_file()
    env = os.environ

    default_timeout = max(5.0, _read_float(env, "REQUEST_TIMEOUT_SECONDS", 60.0))
    all_providers = _build_providers(env, default_timeout)

    raw_order = _read_str(env, "PROVIDER_ORDER", "gemini,groq,nvidia")
    requested = [part.strip().lower() for part in raw_order.split(",") if part.strip()]
    by_name = {provider.name: provider for provider in all_providers}
    ordered: list[ProviderConfig] = []
    for name in requested:
        provider = by_name.get(name)
        if provider is not None and provider not in ordered:
            ordered.append(provider)
    # Any provider omitted from PROVIDER_ORDER is intentionally disabled.
    providers = tuple(ordered)

    origins = tuple(
        origin.strip()
        for origin in _read_str(env, "ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    )

    return Settings(
        providers=providers,
        provider_order=tuple(provider.name for provider in providers),
        system_prompt=_read_str(env, "SERVICE_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
        cache_ttl_s=max(0.0, _read_float(env, "CACHE_TTL_SECONDS", 3600.0)),
        cache_max_entries=max(1, _read_int(env, "CACHE_MAX_ENTRIES", 512)),
        cache_replay_delay_s=max(
            0.0, _read_float(env, "CACHE_REPLAY_DELAY_MS", 8.0) / 1000.0
        ),
        request_timeout_s=default_timeout,
        allowed_origins=origins,
        rate_limit_requests=max(0, _read_int(env, "RATE_LIMIT_REQUESTS", 30)),
        rate_limit_window_s=max(
            1.0, _read_float(env, "RATE_LIMIT_WINDOW_SECONDS", 60.0)
        ),
        expose_error_details=_read_bool(env, "EXPOSE_ERROR_DETAILS", False),
    )
