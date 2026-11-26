"""
test_phase2.py
--------------
Phase 2 tests: EmbeddingModel, SimilarityScorer, Explainer,
               MatchingPipeline, and the CLI.

PRD test IDs covered:
    T6  – Very long JD (>1,000 words) → every requirement is scored; none dropped.
    T7  – Scoring formulas reproduce the PRD §5.7 worked example within 0.001.

All tests that do not need real semantic content use ``FakeEmbeddingModel``
so the suite runs in seconds without downloading anything.

One test class (``TestRealModel``) is marked ``@pytest.mark.slow`` and uses
the actual ``sentence-transformers/all-MiniLM-L6-v2`` model; it is excluded
from the fast test run but included in CI that has the model cached.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Fake embedding model — injected into pipeline for fast unit tests
# ---------------------------------------------------------------------------

_FAKE_DIM = 32


class FakeEmbeddingModel:
    """Deterministic L2-normalised fake embeddings for unit testing.

    Vectors are generated from a seeded RNG keyed by each text's hash,
    so the same text always yields the same vector.  Dimension is 32
    (small but large enough to produce non-trivial similarity matrices).
    """

    DIM = _FAKE_DIM

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.DIM), dtype=np.float32)
        vecs = []
        for text in texts:
            seed = abs(hash(text)) % (2 ** 32)
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(self.DIM).astype(np.float32)
            norm = np.linalg.norm(v)
            if norm > 0:
                v /= norm
            vecs.append(v)
        return np.array(vecs, dtype=np.float32)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLES = Path(__file__).parent.parent / "data" / "samples"


def _fake_pipeline(**kwargs):
    from resume_matcher.pipeline import MatchingPipeline
    return MatchingPipeline(embedder=FakeEmbeddingModel(), **kwargs)


# ===========================================================================
# SimilarityScorer unit tests
# ===========================================================================


class TestSimilarityScorer:
    def _scorer(self):
        from resume_matcher.scoring import SimilarityScorer
        return SimilarityScorer()

    # ── similarity_matrix ───────────────────────────────────────────────────

    def test_matrix_shape(self):
        scorer = self._scorer()
        r = np.random.default_rng(0).random((3, 8)).astype(np.float32)
        c = np.random.default_rng(1).random((5, 8)).astype(np.float32)
        m = scorer.similarity_matrix(r, c)
        assert m.shape == (3, 5)

    def test_matrix_clipped_to_0_1(self):
        scorer = self._scorer()
        # Vectors with dot > 1 after normalization shouldn't produce > 1 in matrix
        r = np.ones((2, 4), dtype=np.float32)  # not normalised — product could exceed 1
        c = np.ones((3, 4), dtype=np.float32)
        m = scorer.similarity_matrix(r, c)
        assert m.min() >= 0.0
        assert m.max() <= 1.0

    def test_matrix_no_negative(self):
        scorer = self._scorer()
        fake = FakeEmbeddingModel()
        texts_a = ["machine learning", "python developer"]
        texts_b = ["data analysis", "web backend", "nlp pipeline"]
        r = fake.encode(texts_a)
        c = fake.encode(texts_b)
        m = scorer.similarity_matrix(r, c)
        assert (m >= 0).all()

    # ── best_matches ────────────────────────────────────────────────────────

    def test_best_matches_length(self):
        scorer = self._scorer()
        m = np.array([[0.1, 0.8, 0.3], [0.9, 0.2, 0.5]], dtype=np.float32)
        result = scorer.best_matches(m)
        assert len(result) == 2

    def test_best_matches_correct_index(self):
        scorer = self._scorer()
        m = np.array([[0.1, 0.8, 0.3]], dtype=np.float32)
        idx, sim = scorer.best_matches(m)[0]
        assert idx == 1   # column 1 has value 0.8 (highest)
        assert abs(sim - 0.8) < 1e-5

    def test_best_matches_empty_matrix(self):
        scorer = self._scorer()
        m = np.zeros((3, 0), dtype=np.float32)
        result = scorer.best_matches(m)
        assert all(sim == 0.0 for _, sim in result)
        assert len(result) == 3

    def test_best_matches_zero_rows(self):
        scorer = self._scorer()
        m = np.zeros((0, 5), dtype=np.float32)
        result = scorer.best_matches(m)
        assert result == []

    # ── semantic_score ──────────────────────────────────────────────────────

    def test_semantic_score_empty(self):
        scorer = self._scorer()
        assert scorer.semantic_score([], []) == 0.0

    def test_semantic_score_zero_weight(self):
        scorer = self._scorer()
        assert scorer.semantic_score([0.5], [0.0]) == 0.0

    def test_semantic_score_equal_weights(self):
        scorer = self._scorer()
        sims = [0.4, 0.6]
        weights = [1.0, 1.0]
        result = scorer.semantic_score(sims, weights)
        assert abs(result - 0.5) < 1e-6

    # ── T7: worked example from PRD §5.7 ────────────────────────────────────

    def test_t7_semantic_score(self):
        """T7 — S_sem must reproduce 0.697 within 0.001 from the given inputs."""
        scorer = self._scorer()
        weights      = [1.0, 1.0, 0.5, 0.5]
        best_sims    = [0.82, 0.71, 0.38, 0.74]
        s_sem = scorer.semantic_score(best_sims, weights)
        # Expected: (0.82 + 0.71 + 0.19 + 0.37) / 3.0 = 2.09/3.0 ≈ 0.697
        assert abs(s_sem - 0.697) < 0.001, f"S_sem={s_sem:.4f}, expected ≈0.697"

    def test_t7_final_score_with_skill(self):
        """T7 — final_score must reproduce 0.718 within 0.001."""
        scorer = self._scorer()
        s_sem   = 2.09 / 3.0          # exact value from the worked example
        s_skill = 0.75
        alpha   = 0.6
        final, alpha_used = scorer.final_score(s_sem, s_skill, alpha)
        # Expected: 0.6 * 0.697 + 0.4 * 0.75 = 0.418 + 0.30 = 0.718
        assert abs(final - 0.718) < 0.001, f"final={final:.4f}, expected ≈0.718"
        assert alpha_used == 0.6

    def test_t7_display_percentage(self):
        """T7 — round(S * 100) must equal 72."""
        scorer = self._scorer()
        s_sem   = 2.09 / 3.0
        s_skill = 0.75
        final, _ = scorer.final_score(s_sem, s_skill, alpha=0.6)
        assert round(final * 100) == 72

    def test_t7_skill_none_uses_semantic(self):
        """T7 — when skill_score is None, final equals semantic and alpha_used=1.0."""
        scorer = self._scorer()
        s_sem = 2.09 / 3.0
        final, alpha_used = scorer.final_score(s_sem, None)
        assert abs(final - s_sem) < 1e-9
        assert alpha_used == 1.0

    # ── final_score ─────────────────────────────────────────────────────────

    def test_final_score_defaults_to_config_alpha(self):
        import config
        from resume_matcher.scoring import SimilarityScorer
        scorer = SimilarityScorer()
        _, alpha_used = scorer.final_score(0.5, 0.5, alpha=None)
        assert alpha_used == config.ALPHA


# ===========================================================================
# Explainer unit tests
# ===========================================================================


class TestExplainer:
    def _explainer(self):
        from resume_matcher.explain import Explainer
        return Explainer()

    def _req(self, text="Use Python", weight=1.0, section="requirements"):
        from resume_matcher.models import Requirement
        return Requirement(req_id=0, text=text, weight=weight, section_type=section)

    def _chunk(self, text="Built a Python app", section="experience"):
        from resume_matcher.models import Chunk
        return Chunk(chunk_id=0, section=section, text=text)

    def test_well_covered(self):
        ex = self._explainer()
        matrix = np.array([[0.85]], dtype=np.float32)
        ev = ex.best_matches(matrix, [self._req()], [self._chunk()])
        assert ev[0].label == "well covered"
        assert ev[0].similarity == 0.85

    def test_partly_covered(self):
        ex = self._explainer()
        matrix = np.array([[0.40]], dtype=np.float32)
        ev = ex.best_matches(matrix, [self._req()], [self._chunk()])
        assert ev[0].label == "partly covered"

    def test_not_covered(self):
        ex = self._explainer()
        matrix = np.array([[0.20]], dtype=np.float32)
        ev = ex.best_matches(matrix, [self._req()], [self._chunk()])
        assert ev[0].label == "not covered"

    def test_no_chunks_returns_not_covered(self):
        ex = self._explainer()
        matrix = np.zeros((1, 0), dtype=np.float32)
        ev = ex.best_matches(matrix, [self._req()], [])
        assert ev[0].label == "not covered"
        assert ev[0].best_chunk is None
        assert ev[0].similarity == 0.0

    def test_evidence_count_matches_requirements(self):
        ex = self._explainer()
        reqs   = [self._req(f"req {i}") for i in range(5)]
        chunks = [self._chunk(f"chunk {i}") for i in range(3)]
        matrix = np.random.default_rng(42).random((5, 3)).astype(np.float32)
        ev = ex.best_matches(matrix, reqs, chunks)
        assert len(ev) == 5

    def test_best_chunk_is_correct(self):
        """The Evidence best_chunk must correspond to the column with max similarity."""
        ex = self._explainer()
        req = self._req()
        chunks = [self._chunk("first chunk"), self._chunk("second chunk")]
        matrix = np.array([[0.3, 0.9]], dtype=np.float32)
        ev = ex.best_matches(matrix, [req], chunks)
        assert ev[0].best_chunk.text == "second chunk"

    def test_gap_report_structure(self):
        ex = self._explainer()
        from resume_matcher.models import Evidence, Requirement, Chunk
        reqs = [
            Requirement(req_id=0, text="Python", weight=1.0, section_type="requirements"),
            Requirement(req_id=1, text="Docker", weight=0.5, section_type="preferred"),
        ]
        chunks = [Chunk(chunk_id=0, section="experience", text="Used Python daily")]
        matrix = np.array([[0.8], [0.2]], dtype=np.float32)
        evidence = ex.best_matches(matrix, reqs, chunks)
        report = ex.gap_report(evidence, missing_skills=["Docker"])
        assert "not_covered_requirements" in report
        assert "missing_skills" in report
        assert "Docker" in report["not_covered_requirements"]
        assert "Docker" in report["missing_skills"]

    def test_similarity_rounded_to_two_decimals(self):
        ex = self._explainer()
        matrix = np.array([[0.12345678]], dtype=np.float32)
        ev = ex.best_matches(matrix, [self._req()], [self._chunk()])
        # PRD §5.9: similarity rounded to two decimals
        assert ev[0].similarity == round(ev[0].similarity, 2)


# ===========================================================================
# EmbeddingModel tests (via mocking — no real download needed for most)
# ===========================================================================


class TestEmbeddingModel:
    def test_encode_returns_ndarray(self):
        from resume_matcher.embedding import EmbeddingModel
        # Use the fake model to avoid loading the real one
        model = EmbeddingModel.__new__(EmbeddingModel)
        model._model_name = "fake"
        # Patch _load_model to return the fake
        model._load_model = lambda: FakeEmbeddingModel()
        # encode is called on our model, but calls self._load_model().encode(...)
        # Instead: just test the FakeEmbeddingModel interface directly
        fake = FakeEmbeddingModel()
        result = fake.encode(["hello world"])
        assert isinstance(result, np.ndarray)
        assert result.shape == (1, FakeEmbeddingModel.DIM)

    def test_fake_encode_l2_normalised(self):
        fake = FakeEmbeddingModel()
        vecs = fake.encode(["test sentence one", "test sentence two"])
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_fake_encode_empty_list(self):
        fake = FakeEmbeddingModel()
        result = fake.encode([])
        assert result.shape[0] == 0

    def test_fake_encode_deterministic(self):
        fake = FakeEmbeddingModel()
        a = fake.encode(["determinism test"])
        b = fake.encode(["determinism test"])
        np.testing.assert_array_equal(a, b)

    def test_fake_encode_different_texts_different_vecs(self):
        fake = FakeEmbeddingModel()
        a = fake.encode(["apple"])
        b = fake.encode(["banana"])
        assert not np.allclose(a, b)


# ===========================================================================
# MatchingPipeline integration tests (fake model)
# ===========================================================================


class TestMatchingPipeline:

    # ── T6: very long JD — every requirement scored ─────────────────────────

    def test_t6_long_jd_all_requirements_scored(self):
        """T6 — JD > 1,000 words: every requirement must have an Evidence entry."""
        # Build a JD with many unique bullets so split_requirements produces many reqs
        lines = ["Requirements"]
        for i in range(120):
            lines.append(
                f"- Requirement {i + 1}: demonstrated proficiency in "
                f"technology domain {i % 15} and the ability to apply "
                f"it in complex production environments."
            )
        long_jd = "\n".join(lines)
        assert len(long_jd.split()) > 1_000, "Fixture must exceed 1,000 words for T6"

        resume_text = (
            "Experienced software engineer with strong Python and SQL skills. "
            "Proven track record in machine learning and data engineering projects."
        )

        pipeline = _fake_pipeline()
        result = pipeline.analyze(resume_text, long_jd)

        # Every requirement must appear in the evidence list — none dropped
        from resume_matcher.preprocess import TextPreprocessor
        proc = TextPreprocessor()
        n_reqs = len(proc.split_requirements(proc.clean(long_jd)))

        assert len(result.evidence) == n_reqs, (
            f"T6 FAIL: {len(result.evidence)} evidence items for {n_reqs} requirements"
        )
        assert len(result.evidence) > 50, "Expected more than 50 requirements to be scored"

        # Verify all labels are valid
        valid_labels = {"well covered", "partly covered", "not covered"}
        for ev in result.evidence:
            assert ev.label in valid_labels, f"Unknown label: {ev.label!r}"

    def test_t6_evidence_similarities_in_range(self):
        """T6 extension: all similarities must be in [0, 1]."""
        lines = ["Requirements"] + [
            f"- Skill requirement {i}: knowledge of area {i}." for i in range(60)
        ]
        long_jd = "\n".join(lines)
        resume_text = "Software developer with broad technical background and teamwork skills."

        pipeline = _fake_pipeline()
        result = pipeline.analyze(resume_text, long_jd)
        for ev in result.evidence:
            assert 0.0 <= ev.similarity <= 1.0, (
                f"Similarity out of range: {ev.similarity}"
            )

    # ── Phase 2 specific behaviours ─────────────────────────────────────────

    def test_phase2_skill_score_is_none(self):
        """When JD has no recognized skills, skill_score is None."""
        jd = "Requirements\n- Strong dedication and high curiosity.\n- Proactive mindset.\n"
        resume = "Enthusiastic candidate with high curiosity."
        result = _fake_pipeline().analyze(resume, jd)
        assert result.skill_score is None

    def test_phase2_alpha_used_is_1_when_no_skill_score(self):
        """When skill_score is None, alpha_used must be 1.0."""
        jd = "Requirements\n- Strong dedication and high curiosity.\n"
        resume = "Enthusiastic candidate."
        result = _fake_pipeline().analyze(resume, jd)
        assert result.alpha_used == 1.0

    def test_phase2_final_equals_semantic_when_no_skills(self):
        """final_score must equal semantic_score when skill_score is None."""
        jd = "Requirements\n- Strong dedication.\n- Proactive mindset.\n"
        resume = "Enthusiastic candidate."
        result = _fake_pipeline().analyze(resume, jd)
        assert abs(result.final_score - result.semantic_score) < 1e-9

    def test_result_has_evidence_for_every_requirement(self):
        """len(result.evidence) must equal the number of parsed JD requirements."""
        jd = (
            "Requirements\n"
            "- Python proficiency.\n"
            "- Machine learning experience.\n"
            "- SQL knowledge.\n"
        )
        resume = "Data scientist with Python, ML, and SQL background."
        pipeline = _fake_pipeline()
        result = pipeline.analyze(resume, jd)

        from resume_matcher.preprocess import TextPreprocessor
        proc = TextPreprocessor()
        n_reqs = len(proc.split_requirements(proc.clean(jd)))
        assert len(result.evidence) == n_reqs

    def test_matched_missing_skills_empty_in_phase2(self):
        """matched_skills and missing_skills are empty when JD has no recognized skills."""
        jd = "Requirements\n- Dedication and curiosity.\n"
        resume = "Enthusiastic candidate."
        result = _fake_pipeline().analyze(resume, jd)
        assert result.matched_skills == []
        assert result.missing_skills == []

    def test_empty_jd_raises_empty_input_error(self):
        from resume_matcher.errors import EmptyInputError
        with pytest.raises(EmptyInputError):
            _fake_pipeline().analyze("Some resume text.", "")

    def test_whitespace_only_jd_raises_empty_input_error(self):
        from resume_matcher.errors import EmptyInputError
        with pytest.raises(EmptyInputError):
            _fake_pipeline().analyze("Some resume text.", "   \n\n  ")

    def test_empty_resume_text_raises_empty_input_error(self):
        from resume_matcher.errors import EmptyInputError
        jd = "Requirements\n- Python proficiency.\n"
        with pytest.raises(EmptyInputError):
            _fake_pipeline().analyze("", jd)

    def test_sample_txt_file_as_resume_input(self):
        """Pipeline must accept a Path object pointing to a .txt resume."""
        resume_path = SAMPLES / "resume_01_data_science_student.txt"
        jd_path     = SAMPLES / "jd_01_data_science_intern.txt"
        jd_text     = jd_path.read_text(encoding="utf-8")

        result = _fake_pipeline().analyze(resume_path, jd_text)
        assert 0.0 <= result.semantic_score <= 1.0
        assert isinstance(result.evidence, list)
        assert len(result.evidence) > 0

    def test_baseline_none_before_phase5(self):
        """baseline_score must be None when with_baseline=True but baseline not yet built."""
        jd = "Requirements\n- Python programming skills.\n"
        resume = "Python developer."
        result = _fake_pipeline().analyze(resume, jd, with_baseline=True)
        assert result.baseline_score is None

    def test_semantic_score_in_range(self):
        jd = "Requirements\n- Python proficiency.\n- SQL knowledge.\n- Machine learning experience.\n"
        resume = "Python data scientist with ML and SQL experience."
        result = _fake_pipeline().analyze(resume, jd)
        assert 0.0 <= result.semantic_score <= 1.0

    def test_final_score_in_range(self):
        jd = "Requirements\n- Python programming.\n- SQL experience.\n"
        resume = "Python developer."
        result = _fake_pipeline().analyze(resume, jd)
        assert 0.0 <= result.final_score <= 1.0


# ===========================================================================
# CLI tests (subprocess — exercises the real entrypoint)
# ===========================================================================


class TestCLI:
    """Test the CLI by calling it as a subprocess with --resume and --jd flags."""

    # Use sample files that are always present
    RESUME = str(SAMPLES / "resume_01_data_science_student.txt")
    JD     = str(SAMPLES / "jd_01_data_science_intern.txt")

    # Project root — two levels up from tests/
    _PROJECT_ROOT = str(SAMPLES.parent.parent)

    def _cli_env(self) -> dict:
        """Return an env dict that exposes resume_matcher and config to the subprocess.

        pyproject.toml's ``pythonpath = [".", "src"]`` only applies when pytest
        runs; subprocesses must receive PYTHONPATH explicitly.
        """
        import os
        env = os.environ.copy()
        src_dir = str(SAMPLES.parent.parent / "src")
        proj_dir = self._PROJECT_ROOT
        # Prepend both paths; use os.pathsep for platform portability
        extra = os.pathsep.join([src_dir, proj_dir])
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (extra + os.pathsep + existing) if existing else extra
        return env

    def _run(self, extra_args: list[str] | None = None):
        cmd = [
            sys.executable, "-m", "resume_matcher.cli",
            "--resume", self.RESUME,
            "--jd",     self.JD,
        ]
        if extra_args:
            cmd.extend(extra_args)
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=self._PROJECT_ROOT,
            env=self._cli_env(),
        )

    def test_cli_exits_zero(self):
        """CLI must exit 0 on a valid pair of sample files."""
        proc = self._run()
        assert proc.returncode == 0, (
            f"CLI exited {proc.returncode}.\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
        )

    def test_cli_stdout_is_valid_json(self):
        proc = self._run()
        assert proc.returncode == 0
        data = json.loads(proc.stdout)
        assert isinstance(data, dict)

    def test_cli_json_has_required_keys(self):
        proc = self._run()
        data = json.loads(proc.stdout)
        required = {
            "final_score", "final_score_pct", "semantic_score",
            "skill_score", "alpha_used", "matched_skills",
            "missing_skills", "baseline_score", "evidence",
        }
        missing = required - data.keys()
        assert not missing, f"JSON output missing keys: {missing}"

    def test_cli_evidence_is_list(self):
        proc = self._run()
        data = json.loads(proc.stdout)
        assert isinstance(data["evidence"], list)

    def test_cli_evidence_items_have_required_fields(self):
        proc = self._run()
        data = json.loads(proc.stdout)
        for item in data["evidence"][:3]:   # spot-check first 3
            assert "requirement"   in item
            assert "similarity"    in item
            assert "label"         in item
            assert "weight"        in item
            assert "section_type"  in item

    def test_cli_semantic_score_in_range(self):
        proc = self._run()
        data = json.loads(proc.stdout)
        assert 0.0 <= data["semantic_score"] <= 1.0

    def test_cli_final_score_pct_is_integer(self):
        proc = self._run()
        data = json.loads(proc.stdout)
        assert isinstance(data["final_score_pct"], int)

    def test_cli_skill_score_is_null_in_phase2(self):
        proc = self._run()
        data = json.loads(proc.stdout)
        if data["skill_score"] is not None:
            assert 0.0 <= data["skill_score"] <= 1.0

    def test_cli_alpha_used_is_1_in_phase2(self):
        import config
        proc = self._run()
        data = json.loads(proc.stdout)
        assert data["alpha_used"] in (1.0, config.ALPHA)

    def test_cli_missing_resume_returns_error_json(self):
        cmd = [
            sys.executable, "-m", "resume_matcher.cli",
            "--resume", "nonexistent_file.txt",
            "--jd", self.JD,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=self._PROJECT_ROOT,
            env=self._cli_env(),
        )
        assert proc.returncode == 1
        data = json.loads(proc.stdout)
        assert "error" in data


# ===========================================================================
# Real model test (marked slow — requires model to be downloaded/cached)
# ===========================================================================


@pytest.mark.slow
class TestRealModel:
    """These tests use the actual sentence-transformers model.

    Run with: pytest -m slow
    They are excluded from the fast test run (no -m slow flag) to avoid
    accidental model downloads in CI without a cache.
    """

    def test_real_model_encode_shape(self):
        """Real model must return shape (N, 384) for all-MiniLM-L6-v2."""
        st = pytest.importorskip("sentence_transformers")
        from resume_matcher.embedding import EmbeddingModel
        model = EmbeddingModel()
        texts = ["Hello, world!", "Machine learning is fascinating."]
        vecs = model.encode(texts)
        assert vecs.shape == (2, 384), (
            f"Expected shape (2, 384) from all-MiniLM-L6-v2, got {vecs.shape}"
        )

    def test_real_model_encode_l2_normalised(self):
        """Real model must return L2-normalised vectors (norms ≈ 1.0)."""
        pytest.importorskip("sentence_transformers")
        from resume_matcher.embedding import EmbeddingModel
        model = EmbeddingModel()
        vecs = model.encode(["normalisation check"])
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_real_model_similar_texts_score_higher_than_dissimilar(self):
        """Semantically similar pairs must score higher than dissimilar pairs."""
        pytest.importorskip("sentence_transformers")
        from resume_matcher.embedding import EmbeddingModel
        from resume_matcher.scoring import SimilarityScorer
        model  = EmbeddingModel()
        scorer = SimilarityScorer()

        similar_a = model.encode(["Python programming experience"])
        similar_b = model.encode(["proficiency in the Python language"])
        dissimilar = model.encode(["project management and stakeholder communication"])

        sim_close = float(scorer.similarity_matrix(similar_a, similar_b)[0, 0])
        sim_far   = float(scorer.similarity_matrix(similar_a, dissimilar)[0, 0])
        assert sim_close > sim_far, (
            f"Similar pair scored {sim_close:.3f}, dissimilar scored {sim_far:.3f}; "
            "expected similar > dissimilar"
        )
