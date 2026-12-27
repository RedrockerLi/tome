"""Abstract base interface for pluggable embedding backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vectors (safe for zero vectors)."""
    mat = np.asarray(arr, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


class EmbeddingBackend(ABC):
    """Unified batch embedding interface."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Stable identifier stored in index manifest to detect model changes."""

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts into L2-normalized float32 vectors of shape (N, D)."""

    def close(self) -> None:
        """Release any backend resources (subprocesses, HTTP clients)."""

    def __enter__(self) -> EmbeddingBackend:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
