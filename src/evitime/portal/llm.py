"""LLM access: one-method protocol, a vLLM (OpenAI-compatible) client, and a fake for tests."""
from __future__ import annotations
from typing import Protocol
import httpx


class LLMClient(Protocol):
    def complete(self, prompt: str) -> str: ...


class VLLMClient:
    def __init__(self, base_url: str, model: str, timeout: float = 120, transport=None):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.http = httpx.Client(timeout=timeout, transport=transport)

    def complete(self, prompt: str) -> str:
        r = self.http.post(self.url, json={"model": self.model, "temperature": 0, "max_tokens": 1500,
                                           "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class FakeLLM:
    def __init__(self, replies: list[str]):
        self.replies, self.calls = list(replies), []

    def complete(self, prompt: str) -> str:
        assert self.replies, "LLM called"
        self.calls.append(prompt)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
