from __future__ import annotations

import hashlib
import math
import random
from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class BgeM3Embedder:
    dim = 1024

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self.model_name = model_name
        self._model = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return [list(map(float, v)) for v in self._model.encode(texts, normalize_embeddings=True)]


class FakeEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            rnd = random.Random(hashlib.sha256(t.encode()).digest())
            v = [rnd.uniform(-1, 1) for _ in range(self.dim)]
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


class OllamaEmbedder:
    """Embeddings from a local Ollama server, e.g. `ollama pull bge-m3` (no PyTorch in this process)."""

    dim = 1024

    def __init__(self, model: str = "bge-m3", base_url: str = "http://localhost:11434", transport=None):
        import httpx

        self.model = model
        self.client = httpx.Client(base_url=base_url, timeout=300.0, transport=transport)

    def embed(self, texts: list[str]) -> list[list[float]]:
        r = self.client.post("/api/embed", json={"model": self.model, "input": texts})
        r.raise_for_status()
        return [list(map(float, v)) for v in r.json()["embeddings"]]


def build_embedder(settings) -> Embedder:
    kind, _, name = settings.embedder.partition(":")
    if kind == "ollama":
        return OllamaEmbedder(name or "bge-m3", base_url=settings.ollama_url)
    if kind == "local":
        return BgeM3Embedder(name or "BAAI/bge-m3")
    raise ValueError(f"unknown embedder {settings.embedder!r}; use local:<model> or ollama:<model>")
