"""Thin OpenAI-compatible client for FuseIA (local server or remote API).

Credentials resolve from environment variables (`OPENAI_BASE_URL`,
`OPENAI_API_KEY`, `OPENAI_MODEL`, or provider-specific `DEEPSEEK_*` /
`FUSEIA_LLM_*` overrides).

Wire conventions:

- **Streaming.** Streaming keeps long reasoning responses flowing past proxy
  idle timeouts; set `FUSEIA_STREAM=0` to disable streaming.
- **reasoning_content.** Reasoning models may stream their chain of thought in
  ``delta.reasoning_content`` and the final answer in ``delta.content``. Both
  are collected; an answer that ends with empty content is treated as a
  retryable error rather than an empty success.
- **No max_tokens to remote providers.** Only loopback endpoints accept
  `LLM_MAX_COMPLETION_TOKENS`, so remote reasoning chains are not truncated.
"""

from __future__ import annotations

import logging
import os
import random
import time
from functools import lru_cache
from typing import Any, Dict, List

import openai
from openai import OpenAI

log = logging.getLogger("FuseIA.llm")

_THINKING_OFF = {"0", "false", "disabled", "off"}
# Retry only these; 4xx contract errors and programming errors must surface.
_RETRYABLE = (openai.APIConnectionError, openai.InternalServerError, openai.RateLimitError)


def _is_loopbase(base_url: str) -> bool:
    return any(h in base_url for h in ("127.0.0.1", "localhost", "::1"))


def resolve_config() -> Dict[str, Any]:
    provider = os.getenv("LLM_PROVIDER", "fuseia").strip().lower()
    if provider == "fuseia":
        # Local OpenAI-compatible inference server (Qwen2.5-3B + role adapters).
        return {
            "provider": "fuseia",
            "base_url": os.getenv("FUSEIA_LLM_BASE_URL", "http://127.0.0.1:18000/v1"),
            "model": os.getenv("FUSEIA_LLM_MODEL", "FuseIA-trained"),
            "api_key": os.getenv("FUSEIA_LLM_API_KEY", "local"),
            "timeout": float(os.getenv("OPENAI_TIMEOUT", "600")),
        }
    if provider == "deepseek":
        return {
            "provider": "deepseek",
            "base_url": (
                os.getenv("DEEPSEEK_BASE_URL")
                or os.getenv("OPENAI_BASE_URL")
                or "https://api.deepseek.com"
            ),
            "model": (
                os.getenv("DEEPSEEK_MODEL")
                or os.getenv("OPENAI_MODEL")
                or "deepseek-chat"
            ),
            "api_key": os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", ""),
            "timeout": float(os.getenv("OPENAI_TIMEOUT", "600")),
        }
    if provider != "openai":
        log.warning("unknown LLM_PROVIDER=%r, falling back to openai", provider)
        provider = "openai"
    return {
        "provider": provider,
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "model": os.getenv("OPENAI_MODEL", ""),
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "timeout": float(os.getenv("OPENAI_TIMEOUT", "600")),
    }


@lru_cache(maxsize=4)
def _get_client(base_url: str, api_key: str, timeout: float) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)


def describe_backend() -> str:
    cfg = resolve_config()
    return f'{cfg["provider"]}:{cfg["model"]}@{cfg["base_url"]}'


def chat(messages: List[Dict[str, str]], temperature: float = 0.0) -> str:
    """One streaming chat completion; returns the assistant content.

    ``reasoning_content`` deltas are collected for diagnostics but not returned.
    Raises when the completion carries no content (truncated reasoning, gateway
    buffering), which callers must treat as a failed call rather than an empty
    answer.
    """

    cfg = resolve_config()
    if not cfg["api_key"]:
        raise RuntimeError(
            f"no API key for provider={cfg['provider']}; "
            "set OPENAI_API_KEY or DEEPSEEK_API_KEY"
        )
    if not cfg["model"]:
        raise RuntimeError(
            f"no model configured for provider={cfg['provider']}; "
            "set OPENAI_MODEL or DEEPSEEK_MODEL"
        )
    client = _get_client(cfg["base_url"], cfg["api_key"], cfg["timeout"])

    # Streaming is the default for remote providers; local servers run non-streaming.
    non_stream = os.getenv("FUSEIA_STREAM", "1").strip().lower() in {"0", "false", "off"}
    kwargs: Dict[str, Any] = {"stream": not non_stream}
    if cfg["provider"] == "fuseia":
        kwargs["stream"] = False
    if _is_loopbase(cfg["base_url"]):
        max_tokens = os.getenv("LLM_MAX_COMPLETION_TOKENS", "").strip()
        if max_tokens:
            kwargs["max_tokens"] = int(max_tokens)
    thinking_disabled = "deepseek" in cfg["model"].lower() and os.getenv(
        "DEEPSEEK_THINKING", ""
    ).strip().lower() in _THINKING_OFF
    if thinking_disabled:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    else:
        # Reasoning-mode endpoints may reject temperature; omit it by default.
        kwargs["temperature"] = temperature

    retries = max(0, int(os.getenv("LLM_CALL_MAX_RETRIES", "3")))
    backoff = float(os.getenv("LLM_CALL_BACKOFF_S", "5"))
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        content_parts: List[str] = []
        reasoning_len = 0
        try:
            response = client.chat.completions.create(
                model=cfg["model"],
                messages=messages,
                **kwargs,
            )
            if not kwargs.get("stream"):
                message = response.choices[0].message
                content_parts.append(message.content or "")
                reasoning_len = len(
                    getattr(message, "reasoning_content", "") or "")
            else:
                for chunk in response:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta is None:
                        continue
                    if delta.content:
                        content_parts.append(delta.content)
                    elif getattr(delta, "reasoning_content", None):
                        reasoning_len += len(delta.reasoning_content)
        except _RETRYABLE as exc:
            last_error = exc
            if content_parts:
                log.warning("stream broke after %d chars of content: %s",
                            sum(map(len, content_parts)), str(exc)[:200])
            if attempt < retries:
                wait = min(backoff * (2 ** attempt) + random.uniform(0, backoff), 120)
                log.warning("attempt %d/%d failed (%s); retry in %.0fs",
                            attempt + 1, retries + 1, str(exc)[:200], wait)
                time.sleep(wait)
                continue
            raise
        content = "".join(content_parts)
        if not content:
            last_error = RuntimeError(
                "completion returned empty content "
                f"(reasoning chars streamed: {reasoning_len}); "
                "the answer was likely truncated inside the reasoning phase")
            if attempt < retries:
                wait = min(backoff * (2 ** attempt) + random.uniform(0, backoff), 120)
                log.warning("attempt %d/%d returned empty content; retry in %.0fs",
                            attempt + 1, retries + 1, wait)
                time.sleep(wait)
            continue
        log.debug("chat ok: %d content chars, %d reasoning chars",
                  len(content), reasoning_len)
        return content
    raise last_error or RuntimeError("unreachable retry state")
