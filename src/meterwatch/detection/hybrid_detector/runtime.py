"""LLM access for the hybrid detector (delegates to :mod:`meterwatch.llm`)."""

from __future__ import annotations

from meterwatch.llm import chat_with_fallback


def generate_with_fallback(
    *,
    backend: str,
    host: str,
    models: list[str],
    system_prompt: str,
    user_prompt: str,
    timeout: float,
    num_predict: int,
    temperature: float,
    think: bool | None = False,
    num_ctx: int = 8192,
) -> tuple[str, str, list[dict[str, str]]]:
    return chat_with_fallback(
        backend=backend,
        host=host,
        models=models,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        timeout=timeout,
        max_tokens=num_predict,
        temperature=temperature,
        think=think,
        num_ctx=num_ctx,
        json_mode=True,
        error_label="detector",
    )
