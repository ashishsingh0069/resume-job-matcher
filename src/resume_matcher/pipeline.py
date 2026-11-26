"""
pipeline.py
-----------
Stage M6: Orchestrating pipeline — chains all processing stages.

Class : MatchingPipeline
Public API (PRD §5.10):
    analyze(resume_input, jd_text, with_baseline=False) -> MatchResult

Design notes:
- analyze() is callable without Streamlit and contains zero UI code.
- The pipeline accepts an optional *embedder* argument for dependency injection
  (used in tests to replace the real model with a fast fake).
- Raises typed errors (ParsingError, EmptyInputError, NoRequirementsError)
  so the caller (UI or CLI) can show friendly messages.
- skill_score is None in Phase 2; Phase 3 will add SkillExtractor.
- Recruiter mode (many resumes vs. one JD) can be added later by calling
  analyze() in a loop; the function signature is designed for this.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Union

import numpy as np

import config as _cfg
from resume_matcher.embedding import EmbeddingModel
from resume_matcher.errors import EmptyInputError, NoRequirementsError, ParsingError
from resume_matcher.explain import Explainer
from resume_matcher.models import JobDescription, MatchResult, ResumeDocument
from resume_matcher.parser import DocumentParser
from resume_matcher.preprocess import TextPreprocessor
from resume_matcher.scoring import SimilarityScorer
from resume_matcher.skills import SkillExtractor

logger = logging.getLogger(__name__)


class MatchingPipeline:
    """Orchestrate the full resume-vs-job-description analysis pipeline.

    Args:
        config:   The config module (defaults to the project-level ``config``).
                  Pass a custom namespace to override thresholds in tests.
        embedder: Optional embedding model to inject.  When *None* (default),
                  an :class:`EmbeddingModel` is created using the model name
                  from *config*.  Pass a fake model in unit tests to avoid
                  downloading the real model.
    """

    def __init__(self, config: Any = _cfg, embedder: Any = None) -> None:
        self._cfg = config
        self._parser = DocumentParser()
        self._prep = TextPreprocessor()
        self._embedder = (
            embedder
            if embedder is not None
            else EmbeddingModel(config.EMBEDDING_MODEL_NAME)
        )
        self._scorer = SimilarityScorer()
        self._explainer = Explainer()
        self._skill_extractor = SkillExtractor()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        resume_input: Union[str, Path, Any],
        jd_text: str,
        with_baseline: bool = False,
    ) -> MatchResult:
        """Run the full analysis pipeline and return a MatchResult.

        Args:
            resume_input: One of:
                - A ``pathlib.Path`` or ``str`` file path to a .pdf/.docx/.txt.
                - A binary file-like object with a ``.name`` attribute
                  (e.g. Streamlit ``UploadedFile``).
                - A plain-text string of resume content (pasted text).
            jd_text:      Job-description text (always pasted; not a file).
            with_baseline: If True, compute and attach the TF-IDF baseline score.
                           Baseline is implemented in Phase 5; this flag is a
                           no-op (returns None) until then.

        Returns:
            :class:`MatchResult` instance.

        Raises:
            ParsingError:        Resume file is unreadable or has no text.
            EmptyInputError:     Resume or JD is empty after cleaning.
            NoRequirementsError: JD yields no extractable requirements.
        """
        t0 = time.perf_counter()

        # Step 1 ─ Parse and sanitise resume
        resume_doc = self._parse_resume(resume_input)

        # Step 2 ─ Parse job description
        jd = self._parse_jd(jd_text)

        # Step 3 ─ Encode requirements and chunks
        req_texts   = [r.text for r in jd.requirements]
        chunk_texts = [c.text for c in resume_doc.chunks]

        req_vecs   = self._embedder.encode(req_texts)       # (R, D)
        chunk_vecs = self._embedder.encode(chunk_texts)     # (C, D) or (0,)

        # Step 4 ─ Build similarity matrix (R × C)
        if chunk_vecs.ndim < 2 or chunk_vecs.shape[0] == 0:
            dim = req_vecs.shape[1] if req_vecs.ndim > 1 else 1
            chunk_vecs = np.empty((0, dim), dtype=np.float32)

        if chunk_vecs.shape[0] == 0:
            matrix = np.zeros((len(req_texts), 0), dtype=np.float32)
        else:
            matrix = self._scorer.similarity_matrix(req_vecs, chunk_vecs)

        # Step 5 ─ Best match per requirement
        raw_best  = self._scorer.best_matches(matrix)
        best_sims = [sim for _, sim in raw_best]
        weights   = [r.weight for r in jd.requirements]

        # Step 6 ─ Semantic score
        sem_score = self._scorer.semantic_score(best_sims, weights)

        # Step 7 ─ Skills (PRD §5.6)
        # Extract from resume (all sections) and JD (non-boilerplate only)
        resume_skills_set = self._skill_extractor.extract(resume_doc.clean_text)
        jd_skills_set = self._skill_extractor.jd_skills(
            jd.text, requirements=jd.requirements
        )
        matched_skills = sorted(resume_skills_set & jd_skills_set)
        missing_skills = sorted(jd_skills_set - resume_skills_set)
        skill_score: float | None = SkillExtractor.skill_score(
            resume_skills_set, jd_skills_set
        )

        # Step 8 ─ Final score
        final_score, alpha_used = self._scorer.final_score(
            sem_score, skill_score, self._cfg.ALPHA
        )

        # Step 9 ─ Evidence (one Evidence object per requirement)
        evidence = self._explainer.best_matches(
            matrix, jd.requirements, resume_doc.chunks
        )

        # Step 10 ─ Optional TF-IDF baseline (Phase 5)
        baseline: float | None = None
        if with_baseline:
            baseline = self._compute_baseline(resume_doc.clean_text, jd.text)

        elapsed = time.perf_counter() - t0
        logger.info("Pipeline completed in %.2f s", elapsed)

        return MatchResult(
            final_score=round(final_score, 6),
            semantic_score=round(sem_score, 6),
            skill_score=skill_score,
            alpha_used=alpha_used,
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            evidence=evidence,
            baseline_score=round(baseline, 6) if baseline is not None else None,
        )

    # ------------------------------------------------------------------
    # Private helpers — parsing
    # ------------------------------------------------------------------

    def _parse_resume(self, resume_input: Any) -> ResumeDocument:
        """Parse, sanitise, clean and chunk the resume."""
        # ── Determine raw text ──────────────────────────────────────────
        if hasattr(resume_input, "read"):
            # Binary file-like object (e.g. Streamlit UploadedFile)
            raw = self._parser.extract_text(resume_input)
            file_name = getattr(resume_input, "name", "uploaded_file")
        else:
            p = Path(str(resume_input))
            if p.exists() and p.is_file():
                raw = self._parser.extract_text(p)
                file_name = p.name
            else:
                # Treat the string itself as resume content (pasted text)
                raw = str(resume_input)
                file_name = "<pasted>"

        # ── Strip contact info immediately (PRD §FR-6, author decision) ─
        raw = self._prep.remove_contact_info(raw)

        if not raw.strip():
            raise EmptyInputError(
                "The resume appears to be empty after cleaning. "
                "Please upload a different file or paste your resume text."
            )

        # ── Clean, section-detect, chunk ────────────────────────────────
        clean = self._prep.clean(raw)
        sections = self._prep.split_sections(clean)
        chunks = self._prep.chunk_resume(sections)

        return ResumeDocument(
            file_name=str(file_name),
            raw_text=raw,
            clean_text=clean,
            sections=sections,
            chunks=chunks,
        )

    def _parse_jd(self, jd_text: str) -> JobDescription:
        """Clean and extract requirements from the JD text."""
        if not jd_text or not jd_text.strip():
            raise EmptyInputError("Please paste the job description.")

        clean = self._prep.clean(jd_text)
        requirements = self._prep.split_requirements(clean)

        if not requirements:
            raise NoRequirementsError(
                "We could not find any requirements in this job description. "
                "Please paste the full posting."
            )

        return JobDescription(text=clean, requirements=requirements)

    # ------------------------------------------------------------------
    # Private helpers — optional baseline (Phase 5 stub)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_baseline(resume_text: str, jd_text: str) -> float | None:
        """Compute the TF-IDF baseline score if the module is available."""
        try:
            from resume_matcher.baseline import KeywordBaseline  # Phase 5
            return KeywordBaseline().tfidf_score(resume_text, jd_text)
        except ImportError:
            logger.warning(
                "Baseline not yet available (Phase 5). "
                "Returning None for baseline_score."
            )
            return None
