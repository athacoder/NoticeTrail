"""Model access: a minimal Ollama client and a mock for tests. CI never calls a model."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

CPU_THREADS = 6  # leaves the rest of a laptop free


@dataclass
class Reply:
    data: dict[str, Any]
    latency_ms: int
    prompt_tokens: int | None = None
    output_tokens: int | None = None


class Model(Protocol):
    name: str

    def identity(self) -> str:
        """A string that changes whenever the model's weights change (for the cache key)."""
        ...

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> Reply: ...


@dataclass
class OllamaModel:
    name: str
    base_url: str = "http://127.0.0.1:11434"
    num_ctx: int = 8192
    seed: int = 0
    timeout: float = 600.0
    gpu: bool = True
    think: bool | None = None  # None leaves it to the model
    _client: httpx.Client = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout)

    @property
    def options(self) -> dict[str, Any]:
        # Extraction is a measurement: greedy decoding with a fixed seed. Checked on Ollama
        # 0.40.6: three identical calls gave byte-identical output.
        base = {"temperature": 0, "seed": self.seed, "num_ctx": self.num_ctx}
        return base if self.gpu else {**base, "num_gpu": 0, "num_thread": CPU_THREADS}

    def identity(self) -> str:
        for m in self._client.get("/api/tags").json().get("models", []):
            if m.get("name") == self.name or m.get("model") == self.name:
                return f"{self.name}@{m['digest']}|{json.dumps(self.options, sort_keys=True)}"
        raise LookupError(f"model {self.name!r} is not installed in Ollama")

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> Reply:
        t0 = time.perf_counter()
        r = self._client.post(
            "/api/chat",
            json={
                **({} if self.think is None else {"think": self.think}),
                "model": self.name,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "format": schema,
                "stream": False,
                "options": self.options,
            },
        )
        r.raise_for_status()
        body = r.json()
        return Reply(
            data=json.loads(body["message"]["content"]),
            latency_ms=int((time.perf_counter() - t0) * 1000),
            prompt_tokens=body.get("prompt_eval_count"),
            output_tokens=body.get("eval_count"),
        )


@dataclass
class MockModel:
    """Answers with `respond(system, user, schema)`; records every call."""

    respond: Callable[[str, str, dict[str, Any]], dict[str, Any]]
    name: str = "mock"
    version: str = "1"
    calls: list[str] = field(default_factory=list)

    def identity(self) -> str:
        return f"mock@{self.version}"

    def chat_json(self, system: str, user: str, schema: dict[str, Any]) -> Reply:
        self.calls.append(user)
        return Reply(self.respond(system, user, schema), latency_ms=0)
