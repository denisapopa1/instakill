"""Adapter around the pretrained sentence encoder.

The third-party model is imported and loaded only when the adapter is first used.
"""
from __future__ import annotations

import numpy as np


class SentenceEncoder:
    """CPU-only adapter for the all-MiniLM-L6-v2 sentence embedding model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode text into normalized NumPy vectors on CPU."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        vectors = self._load_model().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
