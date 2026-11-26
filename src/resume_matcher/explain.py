"""
explain.py
----------
Stage M5 (explainability): Map each requirement to its best-matching resume chunk.

Class : Explainer
Public API (PRD §5.9):
    best_matches(matrix, requirements, chunks, thresholds) -> list[Evidence]
    gap_report(evidence, missing_skills)                   -> dict

The UI must show exact resume chunk text (already contact-info-free) and the
similarity value rounded to two decimals.
"""

from __future__ import annotations

import numpy as np

import config
from resume_matcher.models import Chunk, Evidence, Requirement


class Explainer:
    """Stage M5: Produce Evidence objects and gap reports from a similarity matrix."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def best_matches(
        self,
        matrix: np.ndarray,
        requirements: list[Requirement],
        chunks: list[Chunk],
        thresholds: tuple[float, float] | None = None,
    ) -> list[Evidence]:
        """Link each requirement to its best-matching resume chunk.

        Coverage labels (PRD §5.7, formula 5):
            similarity >= THRESHOLD_WELL   → "well covered"
            similarity >= THRESHOLD_PARTLY → "partly covered"
            similarity <  THRESHOLD_PARTLY → "not covered"

        Args:
            matrix:       Similarity matrix of shape ``(R, C)``.
            requirements: List of R Requirement objects (same row order as matrix).
            chunks:       List of C Chunk objects (same column order as matrix).
            thresholds:   Optional ``(THRESHOLD_PARTLY, THRESHOLD_WELL)`` override.
                          Defaults to ``config.THRESHOLD_PARTLY`` and
                          ``config.THRESHOLD_WELL``.

        Returns:
            List of Evidence objects, one per requirement, in the same order.
        """
        t_partly = thresholds[0] if thresholds else config.THRESHOLD_PARTLY
        t_well   = thresholds[1] if thresholds else config.THRESHOLD_WELL

        evidence: list[Evidence] = []
        for req_idx, req in enumerate(requirements):
            if not chunks or matrix.size == 0 or matrix.shape[1] == 0:
                evidence.append(
                    Evidence(
                        requirement=req,
                        best_chunk=None,
                        similarity=0.0,
                        label="not covered",
                    )
                )
                continue

            row = matrix[req_idx]
            best_idx = int(np.argmax(row))
            sim = float(np.clip(row[best_idx], 0.0, 1.0))

            label = self._coverage_label(sim, t_partly, t_well)

            evidence.append(
                Evidence(
                    requirement=req,
                    best_chunk=chunks[best_idx],
                    similarity=round(sim, 2),
                    label=label,
                )
            )

        return evidence

    def gap_report(
        self,
        evidence: list[Evidence],
        missing_skills: list[str],
    ) -> dict:
        """Summarise uncovered requirements and missing skills.

        Args:
            evidence:       Evidence list from :meth:`best_matches`.
            missing_skills: Skill names required by the JD but absent from resume.

        Returns:
            Dict with keys:
                ``"not_covered_requirements"`` – list of requirement text strings.
                ``"missing_skills"``           – the supplied missing_skills list.
        """
        not_covered = [
            ev.requirement.text
            for ev in evidence
            if ev.label == "not covered"
        ]
        return {
            "not_covered_requirements": not_covered,
            "missing_skills": missing_skills,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _coverage_label(sim: float, t_partly: float, t_well: float) -> str:
        """Return the coverage label for a given similarity value."""
        if sim >= t_well:
            return "well covered"
        if sim >= t_partly:
            return "partly covered"
        return "not covered"
