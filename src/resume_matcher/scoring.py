"""
scoring.py
----------
Stage M4: Semantic similarity scoring.

Class : SimilarityScorer
Public API (PRD §5.5):
    similarity_matrix(req_vecs, chunk_vecs)  -> ndarray  shape (R, C)
    best_matches(matrix)                     -> list[tuple[int, float]]
    semantic_score(best_similarities, weights) -> float
    final_score(semantic, skill, alpha)       -> tuple[float, float]

Formulas (PRD §5.7):
    sim(r, c)  = e_r · e_c,  clipped to [0, 1]
    S_sem      = Σ_r( w_r × max_c sim(r, c) ) / Σ_r w_r
    S_skill    = |K_resume ∩ K_jd| / |K_jd|   (computed in Phase 3)
    S          = alpha × S_sem + (1 − alpha) × S_skill
    If S_skill is None → S = S_sem, alpha_used = 1.0

Worked example that T7 must reproduce within 0.001:
    Requirements + best similarities: (w=1.0, s=0.82), (w=1.0, s=0.71),
                                       (w=0.5, s=0.38), (w=0.5, s=0.74)
    S_sem  = (0.82 + 0.71 + 0.19 + 0.37) / 3.0 = 0.697
    S_skill = 3/4 = 0.75,  alpha = 0.6
    S      = 0.6 × 0.697 + 0.4 × 0.75 = 0.718  →  72%
"""

from __future__ import annotations

import numpy as np

import config


class SimilarityScorer:
    """Stage M4: Cosine-similarity scoring between requirements and resume chunks.

    All inputs are expected to be L2-normalised so that dot product == cosine similarity.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def similarity_matrix(
        self,
        req_vecs: np.ndarray,
        chunk_vecs: np.ndarray,
    ) -> np.ndarray:
        """Compute a (R, C) matrix of cosine similarities.

        Because the vectors are L2-normalised, cosine similarity equals the
        dot product.  Values are clipped to [0, 1].

        Args:
            req_vecs:   float32 array of shape ``(R, D)`` — requirement embeddings.
            chunk_vecs: float32 array of shape ``(C, D)`` — chunk embeddings.

        Returns:
            float32 array of shape ``(R, C)`` with values in ``[0, 1]``.
        """
        matrix = req_vecs @ chunk_vecs.T
        return np.clip(matrix, 0.0, 1.0).astype(np.float32)

    def best_matches(self, matrix: np.ndarray) -> list[tuple[int, float]]:
        """Return the best-matching chunk index and similarity for every requirement.

        Args:
            matrix: Similarity matrix of shape ``(R, C)``.

        Returns:
            List of ``(chunk_index, similarity)`` tuples, one per requirement row.
            If ``C == 0``, every entry is ``(0, 0.0)``.
        """
        if matrix.shape[0] == 0:
            return []
        if matrix.shape[1] == 0:
            return [(0, 0.0)] * matrix.shape[0]

        best_idx = np.argmax(matrix, axis=1)         # shape (R,)
        best_sim = matrix[np.arange(matrix.shape[0]), best_idx]  # shape (R,)

        return [
            (int(idx), float(sim))
            for idx, sim in zip(best_idx.tolist(), best_sim.tolist())
        ]

    def semantic_score(
        self,
        best_similarities: list[float],
        weights: list[float],
    ) -> float:
        """Compute the weighted-average semantic score (PRD §5.7, formula 2).

        S_sem = Σ_r( w_r × s_r ) / Σ_r w_r

        Args:
            best_similarities: Best cosine similarity per requirement (same order).
            weights: Requirement weights (same length as best_similarities).

        Returns:
            float in [0, 1].  Returns 0.0 when the lists are empty or all weights
            are zero.
        """
        if not best_similarities or not weights:
            return 0.0
        total_weight = sum(weights)
        if total_weight == 0.0:
            return 0.0
        numerator = sum(w * s for w, s in zip(weights, best_similarities))
        return numerator / total_weight

    def final_score(
        self,
        semantic: float,
        skill: float | None,
        alpha: float | None = None,
    ) -> tuple[float, float]:
        """Blend semantic and skill scores (PRD §5.7, formula 4).

        S = alpha × S_sem + (1 − alpha) × S_skill
        If S_skill is None: S = S_sem, alpha_used = 1.0.

        Args:
            semantic: Semantic score in [0, 1].
            skill:    Skill score in [0, 1], or None (Phase 2 always passes None).
            alpha:    Blending weight; defaults to ``config.ALPHA``.

        Returns:
            ``(final_score, alpha_used)`` — both are floats.
        """
        if alpha is None:
            alpha = config.ALPHA
        if skill is None:
            return semantic, 1.0
        blended = alpha * semantic + (1.0 - alpha) * skill
        return blended, alpha
