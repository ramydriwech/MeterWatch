"""Unified chat-completion client used by every LLM-backed tool.

Two backends are supported:

* ``ollama`` - a local Ollama server (``/api/chat``), the default for offline work.
* ``groq``   - any OpenAI-compatible endpoint, Groq by default. Configure it with
  ``GROQ_API_KEY`` and optionally ``MW_GROQ_MODEL`` / ``MW_OPENAI_BASE_URL``.

Tools keep passing Ollama-style model tags (``qwen3:4b-instruct``); when the
``groq`` backend receives such a tag it substitutes the configured Groq model,
so the same CLI arguments work against both backends.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

BACKENDS = ("ollama", "groq")
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen3:4b-instruct"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
REASONING_HEADROOM = 1024


class LLMError(RuntimeError):
    """Raised when a chat completion cannot be obtained."""


def normalize_backend(value: str | None) -> str:
    backend = str(value or "ollama").strip().lower().replace("-", "_")
    if backend in {"openai", "openai_compatible"}:
        backend = "groq"
    if backend not in BACKENDS:
        raise ValueError(f"LLM backend must be one of {BACKENDS}, got {value!r}")
    return backend


@lru_cache(maxsize=1)
def _dotenv() -> dict[str, str]:
    """``KEY=VALUE`` pairs from ``./.env`` (git-ignored), for local runs without exports."""
    path = Path.cwd() / ".env"
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def _setting(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name) or _dotenv().get(name)
    if value:
        return value
    try:  # Streamlit secrets, when running inside the app
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


def groq_model() -> str:
    return _setting("MW_GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL


def resolve_model(backend: str, model: str | None) -> str:
    """Return the model name to send to ``backend``.

    Ollama tags contain a colon (``family:tag``); Groq model ids never do, so a
    colon tag sent to Groq is replaced with the configured Groq model.
    """
    backend = normalize_backend(backend)
    if backend == "groq":
        if not model or ":" in model:
            return groq_model()
        return model
    return model or DEFAULT_OLLAMA_MODEL


def _ollama_chat(
    *,
    host: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    num_ctx: int,
    think: bool | None,
) -> str:
    url = (host or DEFAULT_OLLAMA_HOST).rstrip("/") + "/api/chat"
    body: dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx},
    }
    if json_mode:
        body["format"] = "json"
    # Reasoning models (qwen3, ...) otherwise spend the whole budget thinking and
    # return an empty content field.
    if think is not None:
        body["think"] = think
    with httpx.Client(timeout=timeout) as client:
        response = client.post(url, json=body)
    if response.status_code >= 400:
        raise LLMError(f"Ollama HTTP {response.status_code} at {url}: {response.text.strip()}")
    payload = response.json()
    message = payload.get("message") if isinstance(payload, dict) else None
    text = message.get("content") if isinstance(message, dict) else None
    if not text and isinstance(payload, dict):
        text = payload.get("response")
    if not isinstance(text, str) or not text.strip():
        raise LLMError("Empty Ollama response")
    return text.strip()


def _retry_after(response: httpx.Response, attempt: int) -> float:
    header = response.headers.get("retry-after")
    try:
        return min(max(float(header), 0.5), 30.0) if header else min(2.0 * 2**attempt, 30.0)
    except ValueError:
        return min(2.0 * 2**attempt, 30.0)


def _openai_chat(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    api_key: str | None = None,
    max_rate_limit_retries: int = 4,
) -> str:
    api_key = api_key or _setting("GROQ_API_KEY") or _setting("OPENAI_API_KEY")
    if not api_key:
        raise LLMError("GROQ_API_KEY is not set: export it or add it to .streamlit/secrets.toml")
    base_url = (_setting("MW_OPENAI_BASE_URL", DEFAULT_GROQ_BASE_URL) or DEFAULT_GROQ_BASE_URL).rstrip("/")
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if "gpt-oss" in model:  # Groq "openai/gpt-oss-20b", Ollama "gpt-oss:20b" (OpenAI-compatible /v1)
        # Reasoning tokens count against max_tokens: keep them short and give
        # them their own headroom so the JSON answer is not truncated.
        body["reasoning_effort"] = "low"
        body["max_tokens"] = max_tokens + REASONING_HEADROOM
    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=timeout) as client:
        for attempt in range(max_rate_limit_retries + 1):
            response = client.post(f"{base_url}/chat/completions", json=body, headers=headers)
            if response.status_code == 429 and "per day" in response.text:
                break  # daily quota exhausted: waiting seconds will not help
            if response.status_code == 429 and attempt < max_rate_limit_retries:
                time.sleep(_retry_after(response, attempt))
                continue
            if response.status_code == 400 and json_mode and "json" in response.text.lower():
                # The model produced invalid JSON under strict mode: retry free-form,
                # the callers already extract and validate JSON themselves.
                body.pop("response_format", None)
                json_mode = False
                continue
            break
    if response.status_code >= 400:
        raise LLMError(f"LLM API HTTP {response.status_code}: {response.text.strip()[:500]}")
    try:
        text = response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise LLMError(f"Unexpected LLM API payload: {response.text[:300]}") from exc
    if not isinstance(text, str) or not text.strip():
        raise LLMError("Empty LLM API response")
    return text.strip()


def chat(
    *,
    backend: str,
    model: str | None,
    system_prompt: str,
    user_prompt: str,
    host: str | None = None,
    timeout: float = 300,
    temperature: float = 0.1,
    max_tokens: int = 400,
    json_mode: bool = True,
    num_ctx: int = 8192,
    think: bool | None = False,
    api_key: str | None = None,
) -> str:
    """Return the assistant message for one system + user prompt pair.

    ``api_key`` overrides the environment for the ``groq`` backend; pass it
    explicitly instead of exporting a per-user key into a shared process.
    """
    backend = normalize_backend(backend)
    resolved = resolve_model(backend, model)
    if backend == "ollama":
        return _ollama_chat(
            host=host or DEFAULT_OLLAMA_HOST,
            model=resolved,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            num_ctx=num_ctx,
            think=think,
        )
    return _openai_chat(
        model=resolved,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        timeout=timeout,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=json_mode,
        api_key=api_key,
    )


def chat_with_fallback(
    *,
    backend: str,
    models: Sequence[str],
    system_prompt: str,
    user_prompt: str,
    host: str | None = None,
    error_label: str = "LLM",
    **kwargs: Any,
) -> tuple[str, str, list[dict[str, str]]]:
    """Try each model in turn; return ``(text, model_used, errors)``."""
    errors: list[dict[str, str]] = []
    tried: set[str] = set()
    for model in models or [None]:  # type: ignore[list-item]
        resolved = resolve_model(backend, model)
        if resolved in tried:
            continue
        tried.add(resolved)
        try:
            text = chat(
                backend=backend,
                model=resolved,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                host=host,
                **kwargs,
            )
            return text, resolved, errors
        except Exception as exc:
            errors.append({"model": resolved, "error": str(exc)})
    raise LLMError(f"All {error_label} models failed: " + json.dumps(errors, ensure_ascii=False))
