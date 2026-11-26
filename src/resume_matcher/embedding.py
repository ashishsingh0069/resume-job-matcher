"""
embedding.py
------------
Stage M3: Sentence-embedding model wrapper.

Class : EmbeddingModel
Public API : encode(texts: list[str]) -> numpy.ndarray

Key guarantees (PRD §5.4):
- Returns L2-normalised float32 vectors (normalize_embeddings=True), so that
  cosine similarity equals the dot product.
- The underlying SentenceTransformer is loaded once and cached at module level
  (dict keyed by model name); in Streamlit, wrap with st.cache_resource instead.
- No GPU is required; encoding runs on CPU.
- The model name is taken from config.py so it can be swapped without code changes.
"""

from __future__ import annotations

import logging

import numpy as np

import config

logger = logging.getLogger(__name__)

# Module-level cache: model_name -> SentenceTransformer instance.
# Populated lazily on first encode() call for each model name.
_MODEL_CACHE: dict[str, object] = {}


class EmbeddingModel:
    """Encode lists of strings into L2-normalised sentence-embedding vectors.

    Args:
        model_name: HuggingFace model identifier.  Defaults to
                    ``config.EMBEDDING_MODEL_NAME``.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name: str = model_name or config.EMBEDDING_MODEL_NAME

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode *texts* into L2-normalised embedding vectors.

        Args:
            texts: List of strings to encode.  An empty list returns an
                   array of shape ``(0,)``.

        Returns:
            float32 numpy array of shape ``(len(texts), embedding_dim)``.
            Each row has unit L2 norm, so ``row_i · row_j == cosine_sim(i, j)``.
        """
        if not texts:
            return np.empty((0,), dtype=np.float32)

        model = self._load_model()
        vecs: np.ndarray = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        )
        return vecs.astype(np.float32)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_model(self):
        """Return the cached SentenceTransformer, loading it on first call."""
        if self._model_name not in _MODEL_CACHE:
            # Import deferred so the module loads even without the package.
            from sentence_transformers import SentenceTransformer  # type: ignore

            logger.info(
                "Loading embedding model '%s'. "
                "The first run downloads it and can take a minute.",
                self._model_name,
            )
            try:
                _MODEL_CACHE[self._model_name] = SentenceTransformer(
                    self._model_name, device="cpu", local_files_only=True
                )
            except Exception:
                _MODEL_CACHE[self._model_name] = SentenceTransformer(
                    self._model_name, device="cpu"
                )
            logger.info("Embedding model '%s' loaded.", self._model_name)

        return _MODEL_CACHE[self._model_name]
