"""Window, InfLLM-style, and model backends used by the evaluation runner."""

from __future__ import annotations

import json
import math
import os
import urllib.request
from pathlib import Path


def window_context(series, window=256):
    values = flatten_series(series)
    return values[-window:]


def flatten_series(series):
    if isinstance(series, dict):
        first = next(iter(series.values()))
        return flatten_series(first)
    if series and isinstance(series[0], list):
        return [float(x) for row in series for x in row]
    return [float(x) for x in series]


def block_features(block):
    if not block:
        return [0.0, 0.0, 0.0]
    mean = sum(block) / len(block)
    var = sum((x - mean) ** 2 for x in block) / len(block)
    slope = (block[-1] - block[0]) / max(len(block) - 1, 1)
    return [mean, math.sqrt(var), slope]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def infllm_context(series, window=256, block=128, top_k=8):
    values = flatten_series(series)
    if len(values) <= window:
        return values
    history = values[:-window]
    current = values[-window:]
    blocks = [history[i : i + block] for i in range(0, len(history), block) if history[i : i + block]]
    query = block_features(current)
    ranked = sorted(blocks, key=lambda item: cosine(block_features(item), query), reverse=True)
    retrieved = [value for chunk in ranked[:top_k] for value in chunk]
    return retrieved + current


def format_prompt(question, series, method, window=256):
    if method == "window":
        context = window_context(series, window)
    elif method == "infllm":
        context = infllm_context(series, window)
    else:
        context = flatten_series(series)
    preview = ", ".join(f"{x:.4f}" for x in context[:512])
    return (
        f"Method: {method}\n"
        f"Question: {question}\n"
        f"Visible series ({len(context)} points): [{preview}]\n"
        "Return only the answer."
    )


class LocalCheckpointBackend:
    def __init__(self, checkpoint):
        from timeautomem.reader import LocalReader

        self.reader = LocalReader.from_checkpoint(checkpoint)

    def generate(self, prompt, series=None):
        text, usage = self.reader.generate(prompt)
        return text, usage


class OpenAICompatBackend:
    def __init__(self, model, endpoint, api_key=None):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint = self.endpoint + "/chat/completions"
        self.api_key = api_key

    def generate(self, prompt, series=None):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage") or {}
        return text, {
            "prompt": usage.get("prompt_tokens", 0),
            "completion": usage.get("completion_tokens", 0),
            "total": usage.get("total_tokens", 0),
        }


def build_backend(name, checkpoint=None):
    name = name.lower()
    if name in {"qwen3-tsvl-4b", "timeautomem", "qwen"}:
        if not checkpoint:
            raise ValueError("Qwen3-TSVL-4B requires --checkpoint")
        return LocalCheckpointBackend(checkpoint)
    if name in {"gpt-4o", "gpt-4o-0806"}:
        return OpenAICompatBackend(
            os.environ.get("TIME_AUTOMEM_GPT4O_MODEL", "gpt-4o-2024-08-06"),
            os.environ.get("TIME_AUTOMEM_OPENAI_BASE", "https://api.openai.com/v1"),
            os.environ.get("OPENAI_API_KEY") or os.environ.get("TIME_AUTOMEM_OPENAI_API_KEY"),
        )
    if name in {"gemini", "gemini-3-pro"}:
        return OpenAICompatBackend(
            os.environ.get("TIME_AUTOMEM_GEMINI_MODEL", "gemini-3-pro"),
            os.environ.get(
                "TIME_AUTOMEM_GEMINI_BASE",
                "https://generativelanguage.googleapis.com/v1beta/openai",
            ),
            os.environ.get("GEMINI_API_KEY") or os.environ.get("TIME_AUTOMEM_GEMINI_API_KEY"),
        )
    if name in {"chatts", "chatts-14b"}:
        endpoint = os.environ.get("TIME_AUTOMEM_CHATTS_BASE")
        if not endpoint:
            raise ValueError("ChatTS-14B requires TIME_AUTOMEM_CHATTS_BASE")
        return OpenAICompatBackend(
            os.environ.get("TIME_AUTOMEM_CHATTS_MODEL", "ChatTS-14B"),
            endpoint,
            os.environ.get("TIME_AUTOMEM_CHATTS_API_KEY"),
        )
    raise ValueError(f"Unknown model backend: {name}")
