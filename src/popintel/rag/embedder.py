"""CPU-only text embedders for PopIntel Hybrid Methodology RAG (T5.5 / AGENT-01 / ADR-021).

Provides two embedders sharing the same ``TextEmbedder`` protocol:
- ``HashingEmbedder``: deterministic, zero-network 384-dim feature-hashing embedder for offline CI.
- ``FastEmbedEmbedder``: ONNX Runtime CPU wrapper around ``BAAI/bge-small-en-v1.5`` (384 dims) with
  a persistent cache directory (``FASTEMBED_CACHE_PATH`` or ``~/.cache/fastembed``).

All returned matrices are ``np.float32`` of shape ``(n, dim)`` with zero-norm-safe L2 normalization.
"""

from __future__ import annotations

import hashlib
import os
import re
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from popintel.config import load_agent_config

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NORM_EPS = 1e-12


class TextEmbedder(Protocol):
    """Protocol implemented by deterministic hashing and FastEmbed ONNX embedders."""

    @property
    def name(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]: ...

    def embed_query(self, text: str) -> NDArray[np.float32]: ...


def l2_normalize_rows(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    """L2-normalize each row of a 2D float32 matrix while guarding zero-norm rows against NaN."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}.")
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > _NORM_EPS, norms, np.float32(1.0))
    normalized = np.where(norms > _NORM_EPS, arr / safe_norms, np.float32(0.0))
    return np.asarray(normalized, dtype=np.float32)


def default_fastembed_cache_dir() -> Path:
    """Resolve persistent FastEmbed cache directory (falls back to /tmp when home is read-only)."""
    env_override = os.environ.get("FASTEMBED_CACHE_PATH", "").strip()
    cache_path = Path(env_override) if env_override else (Path.home() / ".cache" / "fastembed")
    try:
        cache_path.mkdir(parents=True, exist_ok=True)
    except OSError:
        import tempfile

        cache_path = Path(tempfile.gettempdir()) / "popintel_fastembed"
        cache_path.mkdir(parents=True, exist_ok=True)
    return cache_path


class HashingEmbedder:
    """Deterministic offline 384-dim signed feature-hashing embedder for CI & unit tests."""

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError(f"Embedding dim must be positive, got {dim}.")
        self._dim = int(dim)
        self._name = f"hashing_embedder_{self._dim}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> NDArray[np.float32]:
        vec = np.zeros(self._dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec
        # Combine unigrams and bigrams for richer lexical geometry
        features: list[str] = list(tokens)
        if len(tokens) >= 2:
            features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw_int = struct.unpack("<Q", digest)[0]
            bucket = int(raw_int % self._dim)
            sign = np.float32(1.0 if ((raw_int >> 63) & 1) == 0 else -1.0)
            vec[bucket] += sign
        return vec

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        mat = np.vstack([self._embed_one(t) for t in texts]).astype(np.float32, copy=False)
        return l2_normalize_rows(mat)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        mat = self.embed_documents([text])
        return np.asarray(mat[0], dtype=np.float32)


class FastEmbedEmbedder:
    """CPU-only ONNX Runtime FastEmbed wrapper with persistent cache and float32 normalization."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        dim: int | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        ret_cfg = load_agent_config().retrieval
        self._model_name = model_name or ret_cfg.embedding_model
        self._dim = int(dim if dim is not None else ret_cfg.embedding_dim)
        self._cache_dir = cache_dir if cache_dir is not None else default_fastembed_cache_dir()
        self._model: Any | None = None

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=str(self._cache_dir),
            )
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        model = self._get_model()
        vectors = list(model.embed(list(texts)))
        mat = np.asarray(vectors, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[1] != self._dim:
            raise ValueError(
                f"FastEmbed model {self._model_name!r} returned shape {mat.shape}, "
                f"expected ({len(texts)}, {self._dim})."
            )
        return l2_normalize_rows(mat)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        mat = self.embed_documents([text])
        return np.asarray(mat[0], dtype=np.float32)


def _is_fastembed_available() -> bool:
    """Return True iff the optional fastembed package can be imported."""
    import importlib.util

    return importlib.util.find_spec("fastembed") is not None


def resolve_embedder(
    embedder_name: str | None = None,
    *,
    dim: int | None = None,
    cache_dir: Path | None = None,
) -> TextEmbedder:
    """Resolve an embedder name ('hashing_embedder*' or FastEmbed model ID) to a TextEmbedder.

    On Vercel serverless runtimes (``VERCEL`` env var set) or when ``fastembed`` is not installed,
    gracefully falls back to ``HashingEmbedder`` so cold starts never fail on missing ONNX caches.
    """
    ret_cfg = load_agent_config().retrieval
    eff_dim = int(dim if dim is not None else ret_cfg.embedding_dim)
    target = (embedder_name or ret_cfg.embedding_model).strip()
    if target.lower().startswith("hashing_embedder"):
        return HashingEmbedder(dim=eff_dim)
    if os.environ.get("VERCEL") or not _is_fastembed_available():
        return HashingEmbedder(dim=eff_dim)
    return FastEmbedEmbedder(model_name=target, dim=eff_dim, cache_dir=cache_dir)
