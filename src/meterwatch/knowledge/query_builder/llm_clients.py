from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

DEFAULT_OLLAMA_MODEL = "qwen3:4b-instruct"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"


class QueryLLMClient(Protocol):
    backend: str
    model: str
    def generate(self, *, system_prompt: str, user_prompt: str) -> str: ...


@dataclass
class OllamaQueryLLMClient:
    model: str = DEFAULT_OLLAMA_MODEL
    host: str = DEFAULT_OLLAMA_HOST
    timeout_s: int = 300
    temperature: float = 0.1
    num_predict: int = 300
    backend: str = "ollama"

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        url = self.host.rstrip("/") + "/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            # A reasoning model would otherwise spend num_predict on its thinking
            # trace and return an empty content.
            "think": False,
            "options": {
                "temperature": float(self.temperature),
                "num_predict": int(self.num_predict),
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
                body = response.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama request failed at {url}: {exc}") from exc

        try:
            parsed = json.loads(body)
            text = str((parsed.get("message") or {}).get("content") or "").strip()
        except Exception as exc:
            raise RuntimeError("Ollama returned an invalid /api/chat response.") from exc
        if not text:
            raise RuntimeError("Empty response from Ollama.")
        return text


@dataclass
class GroqQueryLLMClient:
    """Query generation through an OpenAI-compatible API (Groq by default)."""

    model: str | None = None
    timeout_s: int = 300
    temperature: float = 0.1
    num_predict: int = 300
    backend: str = "groq"

    def __post_init__(self):
        from meterwatch.llm import resolve_model

        self.model = resolve_model("groq", self.model)

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        from meterwatch.llm import chat

        return chat(
            backend="groq",
            model=self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=self.timeout_s,
            temperature=self.temperature,
            max_tokens=self.num_predict,
            json_mode=True,
        )


def create_llm_client(
    *,
    llm_backend: str,
    llm_model: str | None,
    ollama_host: str = DEFAULT_OLLAMA_HOST,
    llm_timeout: int = 300,
    temperature: float = 0.1,
    num_predict: int = 300,
) -> QueryLLMClient:
    if llm_backend == "ollama":
        return OllamaQueryLLMClient(
            model=llm_model or DEFAULT_OLLAMA_MODEL,
            host=ollama_host,
            timeout_s=llm_timeout,
            temperature=temperature,
            num_predict=num_predict,
        )
    if llm_backend == "groq":
        return GroqQueryLLMClient(
            model=llm_model,
            timeout_s=llm_timeout,
            temperature=temperature,
            num_predict=num_predict,
        )
    raise ValueError("llm_backend must be one of: ollama, groq.")
