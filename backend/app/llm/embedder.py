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
