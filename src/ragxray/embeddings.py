"""Optional Ollama embedding provider adapter (pure stdlib urllib)."""

from __future__ import annotations

import json
import math
from typing import Sequence
from urllib.error import URLError
from urllib.request import Request, urlopen


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


class OllamaEmbeddingProvider:
    """Minimal zero-dependency client for Ollama's local embedding endpoints.

    Tries ``/api/embed`` (batch) first and falls back to ``/api/embeddings``
    for older Ollama servers. Never required for core BM25/TF-IDF/hybrid runs.
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post_json(self, path: str, payload: dict[str, object]) -> dict[str, object]:
        data = json.dumps(payload).encode("utf-8")
        req = Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))

    def is_available(self) -> bool:
        """Return True if the Ollama server responds on ``/api/tags``."""
        try:
            with urlopen(f"{self.base_url}/api/tags", timeout=min(self.timeout, 3.0)) as resp:  # noqa: S310
                return resp.status == 200
        except (URLError, TimeoutError, OSError):
            return False

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts via Ollama, returning one float vector per text."""
        if not texts:
            return []
        try:
            response = self._post_json(
                "/api/embed",
                {"model": self.model, "input": texts},
            )
            vectors = response.get("embeddings")
            if isinstance(vectors, list) and len(vectors) == len(texts):
                return [[float(v) for v in vec] for vec in vectors]
        except (URLError, TimeoutError, OSError, KeyError, ValueError):
            pass

        # Fallback to legacy single-prompt endpoint
        results: list[list[float]] = []
        for text in texts:
            response = self._post_json(
                "/api/embeddings",
                {"model": self.model, "prompt": text},
            )
            vec = response.get("embedding")
            if not isinstance(vec, list):
                raise RuntimeError(f"Ollama returned unexpected embedding payload for model '{self.model}'.")
            results.append([float(v) for v in vec])
        return results

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([text])[0]
