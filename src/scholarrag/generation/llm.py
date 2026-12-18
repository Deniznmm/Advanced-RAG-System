"""LLM providers.

* :class:`OpenAICompatibleLLM` -- OpenAI, Ollama, vLLM, LM Studio, Groq, OpenRouter, Together ...
* :class:`AnthropicLLM` -- Claude models via the Messages API
* :class:`ExtractiveLLM` -- deterministic, offline "LLM" that composes answers from the
  retrieved evidence. It keeps every pipeline runnable (tests, CI, demos) with no API key.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Any

from scholarrag.text import split_sentences, tokenize

Message = dict[str, str]


class LLM(ABC):
    name = "llm"
    is_offline = False

    @abstractmethod
    def chat(self, messages: list[Message], *, temperature: float = 0.0, max_tokens: int = 800,
             json_mode: bool = False) -> str:
        ...

    def complete_json(self, messages: list[Message], **kw: Any) -> dict[str, Any]:
        raw = self.chat(messages, json_mode=True, **kw)
        return parse_json_block(raw)


def parse_json_block(raw: str) -> dict[str, Any]:
    """Robustly pull the first JSON object out of a model response (handles ```json fences)."""
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fence:
        raw = fence.group(1)
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object in model output: {raw[:200]!r}")
    return json.loads(raw[start : end + 1])


class OpenAICompatibleLLM(LLM):
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 120) -> None:
        import httpx

        self.name = model or os.getenv("SCHOLARRAG_LLM_MODEL", "gpt-4.1-mini")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "ollama")
        self._client = httpx.Client(timeout=timeout)

    def chat(self, messages: list[Message], *, temperature: float = 0.0, max_tokens: int = 800,
             json_mode: bool = False) -> str:
        payload: dict[str, Any] = {"model": self.name, "messages": messages,
                                   "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        r = self._client.post(f"{self.base_url}/chat/completions", json=payload,
                              headers={"Authorization": f"Bearer {self.api_key}"})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""


class AnthropicLLM(LLM):
    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 120) -> None:
        import httpx

        self.name = model or os.getenv("SCHOLARRAG_LLM_MODEL", "claude-sonnet-5-5")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self._client = httpx.Client(timeout=timeout)

    def chat(self, messages: list[Message], *, temperature: float = 0.0, max_tokens: int = 800,
             json_mode: bool = False) -> str:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        if json_mode:
            system += "\nRespond with a single valid JSON object and nothing else."
        payload = {"model": self.name, "max_tokens": max_tokens, "temperature": temperature,
                   "system": system.strip(), "messages": [m for m in messages if m["role"] != "system"]}
        r = self._client.post("https://api.anthropic.com/v1/messages", json=payload,
                              headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])


class ExtractiveLLM(LLM):
    """Offline fallback that answers by selecting the most query-relevant evidence sentences.

    It understands the structured prompts produced by :mod:`scholarrag.generation.prompts`
    (the context block is delimited by ``<context>`` tags) and cites sources as ``[n]``.
    """

    name = "extractive-offline"
    is_offline = True

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def chat(self, messages: list[Message], *, temperature: float = 0.0, max_tokens: int = 800,
             json_mode: bool = False) -> str:
        user = messages[-1]["content"]
        if json_mode:
            return json.dumps({"note": "offline model: structured outputs are produced by rule-based extractors"})
        q = re.search(r"<question>(.*?)</question>", user, flags=re.DOTALL)
        ctx = re.search(r"<context>(.*?)</context>", user, flags=re.DOTALL)
        question = q.group(1).strip() if q else user
        if not ctx:
            return ("I can answer this from general knowledge, but the offline demo model has no "
                    "parametric knowledge. Configure an LLM provider for a full answer.")
        blocks = re.findall(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\Z)", ctx.group(1), flags=re.DOTALL)
        q_terms = set(tokenize(question))
        scored: list[tuple[float, int, str]] = []
        for num, body in blocks:
            body = re.sub(r"^#+ .*$", "", body, flags=re.MULTILINE)  # drop markdown headings
            for s in split_sentences(body):
                t = set(tokenize(s))
                if not t:
                    continue
                overlap = len(q_terms & t)
                scored.append((overlap / (len(q_terms) ** 0.5 * len(t) ** 0.25 + 1e-9), int(num), s))
        scored.sort(key=lambda x: -x[0])
        picked = [x for x in scored[: self.max_sentences] if x[0] > 0]
        if not picked:
            return "The provided sources do not contain enough information to answer this question."
        return " ".join(f"{s} [{n}]" for _, n, s in picked)


def get_llm(provider: str | None = None, model: str | None = None, **kwargs: Any) -> LLM:
    """Resolve a provider from args or env (``SCHOLARRAG_LLM_PROVIDER``); defaults to offline."""
    p = (provider or os.getenv("SCHOLARRAG_LLM_PROVIDER", "offline")).lower()
    if p in ("offline", "extractive", "none"):
        return ExtractiveLLM()
    if p in ("openai", "ollama", "vllm", "openrouter", "groq", "together", "lmstudio"):
        if p == "ollama":
            kwargs.setdefault("base_url", os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
        return OpenAICompatibleLLM(model=model, **kwargs)
    if p in ("anthropic", "claude"):
        return AnthropicLLM(model=model, **kwargs)
    raise KeyError(f"Unknown LLM provider '{provider}'")
