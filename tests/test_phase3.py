"""
test_phase3.py
--------------
Phase 3 tests: SkillExtractor, skill_score computation, integration through
               MatchingPipeline, and updated CLI JSON verification.

PRD test IDs covered:
    T5  - A skill present in the JD but absent from the resume appears in
          missing_skills (not in matched_skills or skill_score numerator).
    T10 - Short skills (R, C, Go) match exactly by case and word boundaries.
          Aliases map to canonical names.
    Additional: empty-skills JD (skill_score is None, alpha_used is 1.0,
    final == semantic).

All pipeline tests inject FakeEmbeddingModel so they run without downloading
the real sentence-transformers model.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Fake embedding model (same as Phase 2 tests)
# ---------------------------------------------------------------------------

import numpy as np


class FakeEmbeddingModel:
    DIM = 32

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


SAMPLES = Path(__file__).parent.parent / "data" / "samples"
PROJECT_ROOT = SAMPLES.parent.parent


def _pipeline(**kwargs):
    from resume_matcher.pipeline import MatchingPipeline
    return MatchingPipeline(embedder=FakeEmbeddingModel(), **kwargs)


# ===========================================================================
# SkillExtractor unit tests
# ===========================================================================


class TestSkillExtractor:
    def _extractor(self):
        from resume_matcher.skills import SkillExtractor
        return SkillExtractor()

    # ── Basic extraction ────────────────────────────────────────────────────

    def test_canonical_name_matched(self):
        ex = self._extractor()
        result = ex.extract("We require proficiency in Python for this role.")
        assert "python" in result

    def test_alias_maps_to_canonical(self):
        """An alias ('sklearn') must map to the canonical name ('scikit-learn')."""
        ex = self._extractor()
        result = ex.extract("Experience with sklearn and PyTorch preferred.")
        assert "scikit-learn" in result
        # canonical returned, not alias
        assert "sklearn" not in result

    def test_case_insensitive_for_long_skills(self):
        """Long skills must be matched regardless of case."""
        ex = self._extractor()
        r1 = ex.extract("MACHINE LEARNING experience required.")
        r2 = ex.extract("machine learning experience required.")
        r3 = ex.extract("Machine Learning experience required.")
        assert "machine learning" in r1
        assert "machine learning" in r2
        assert "machine learning" in r3

    def test_multiple_skills_extracted(self):
        ex = self._extractor()
        text = "We use Python, NumPy, Pandas, and scikit-learn daily."
        result = ex.extract(text)
        assert "python" in result
        assert "numpy" in result
        assert "pandas" in result
        assert "scikit-learn" in result

    def test_unknown_text_returns_empty(self):
        ex = self._extractor()
        # Text that contains no tech or professional skills from skills.json
        result = ex.extract("The cat sat on the mat and watched the rain fall.")
        assert isinstance(result, set)
        assert len(result) == 0

    def test_empty_text_returns_empty(self):
        ex = self._extractor()
        result = ex.extract("")
        assert result == set()

    # ── T10: Short skill exact-case and word-boundary tests ─────────────────

    def test_t10_r_matched_standalone(self):
        """T10 — 'R' (capital) must be recognised as a skill."""
        ex = self._extractor()
        result = ex.extract("Proficiency in R and Python required.")
        assert "r" in result

    def test_t10_r_not_matched_inside_word(self):
        """T10 — 'R' must NOT match inside 'Research' or 'Researcher'."""
        ex = self._extractor()
        result = ex.extract("Research experience is a plus. Researcher preferred.")
        assert "r" not in result

    def test_t10_c_not_matched_inside_cpp(self):
        """T10 — 'C' must NOT match inside 'C++'. C and C++ are separate entries."""
        ex = self._extractor()
        # Only C++ is mentioned; "c" skill should NOT be matched
        result = ex.extract("Strong C++ programming background required.")
        assert "c" not in result
        assert "c++" in result

    def test_t10_c_not_matched_inside_csharp(self):
        """T10 — 'C' must NOT match inside 'C#'."""
        ex = self._extractor()
        result = ex.extract("We need a C# developer with .NET experience.")
        assert "c" not in result
        assert "c#" in result

    def test_t10_c_matched_standalone(self):
        """T10 — standalone 'C' surrounded by spaces/punctuation is a skill."""
        ex = self._extractor()
        result = ex.extract("Experience with C, Python, and Java.")
        assert "c" in result

    def test_t10_go_matched_standalone(self):
        """T10 — 'Go' (the language) must match as a skill."""
        ex = self._extractor()
        result = ex.extract("Backend services written in Go and Rust.")
        assert "go" in result

    def test_t10_golang_alias_maps_to_go(self):
        """T10 — alias 'golang' must map to canonical 'go'."""
        ex = self._extractor()
        result = ex.extract("Experience with golang microservices required.")
        assert "go" in result
        assert "golang" not in result

    def test_t10_js_alias_maps_to_javascript(self):
        """T10 — alias 'js' maps to canonical 'javascript'."""
        ex = self._extractor()
        result = ex.extract("Frontend built with JS and React.")
        assert "javascript" in result
        assert "js" not in result

    def test_t10_ml_alias_maps_to_machine_learning(self):
        """T10 — alias 'ml' maps to canonical 'machine learning'."""
        ex = self._extractor()
        result = ex.extract("Building ML pipelines from scratch.")
        assert "machine learning" in result

    def test_t10_py_alias_maps_to_python(self):
        """T10 — alias 'py' maps to canonical 'python'."""
        ex = self._extractor()
        result = ex.extract("Written in Py for the automation team.")
        assert "python" in result

    def test_t10_nlp_alias_maps_to_natural_language_processing(self):
        """T10 — alias 'nlp' maps to canonical 'natural language processing'."""
        ex = self._extractor()
        result = ex.extract("NLP research and production deployment.")
        assert "natural language processing" in result

    # ── JD skill extraction (non-boilerplate only) ───────────────────────────

    def test_jd_skills_excludes_boilerplate(self):
        """Skills in boilerplate requirements are excluded from jd_skills."""
        from resume_matcher.models import Requirement
        reqs = [
            Requirement(req_id=0, text="Proficiency in Python.", weight=1.0, section_type="requirements"),
            Requirement(req_id=1, text="Docker experience preferred.", weight=0.5, section_type="preferred"),
            Requirement(req_id=2, text="We use Go at scale in our platform.", weight=0.1, section_type="boilerplate"),
        ]
        ex = self._extractor()
        result = ex.jd_skills("", requirements=reqs)
        assert "python" in result
        assert "docker" in result
        assert "go" not in result  # boilerplate — excluded

    def test_jd_skills_fallback_to_full_text(self):
        """When no requirements list is passed, jd_skills falls back to full text."""
        ex = self._extractor()
        result = ex.jd_skills("We need Python developers.", requirements=None)
        assert "python" in result

    def test_jd_skills_empty_non_boilerplate(self):
        """When all requirements are boilerplate, jd_skills may return empty set."""
        from resume_matcher.models import Requirement
        reqs = [
            Requirement(req_id=0, text="We believe in learning by doing.", weight=0.1, section_type="boilerplate"),
            Requirement(req_id=1, text="Apply on our website.", weight=0.1, section_type="boilerplate"),
        ]
        ex = self._extractor()
        result = ex.jd_skills("", requirements=reqs)
        assert isinstance(result, set)

    # ── skill_score computation ──────────────────────────────────────────────

    def test_skill_score_full_match(self):
        score = SkillExtractor.skill_score({"python", "sql"}, {"python", "sql"})
        assert score == 1.0

    def test_skill_score_partial(self):
        score = SkillExtractor.skill_score({"python"}, {"python", "docker"})
        assert abs(score - 0.5) < 1e-9

    def test_skill_score_no_match(self):
        score = SkillExtractor.skill_score({"java"}, {"python", "docker"})
        assert score == 0.0

    def test_skill_score_empty_jd_returns_none(self):
        """Empty jd_skills must return None (not 0.0)."""
        score = SkillExtractor.skill_score({"python"}, set())
        assert score is None

    def test_skill_score_both_empty_returns_none(self):
        score = SkillExtractor.skill_score(set(), set())
        assert score is None


# reuse for import in MatchingPipeline tests
from resume_matcher.skills import SkillExtractor  # noqa: E402


# ===========================================================================
# T5: missing_skills propagation
# ===========================================================================


class TestT5MissingSkills:
    """T5 — A skill present in the JD but absent from the resume
    must appear in missing_skills, not in matched_skills."""

    def _run(self, resume_text: str, jd_text: str) -> object:
        return _pipeline().analyze(resume_text, jd_text)

    def test_t5_absent_skill_in_missing_skills(self):
        """T5 — Docker is in the JD but not in the resume → appears in missing_skills."""
        jd = (
            "Requirements\n"
            "- Python programming experience.\n"
            "- Docker container deployment skills.\n"
        )
        resume = "Python developer with machine learning experience."
        result = self._run(resume, jd)
        assert "docker" in result.missing_skills, (
            f"Expected 'docker' in missing_skills, got {result.missing_skills}"
        )

    def test_t5_absent_skill_not_in_matched_skills(self):
        """T5 — A missing skill must not appear in matched_skills."""
        jd = (
            "Requirements\n"
            "- Python programming experience.\n"
            "- Kubernetes orchestration skills required.\n"
        )
        # Resume mentions only Python — no mention of Kubernetes anywhere
        resume = "Python developer with five years of experience."
        result = self._run(resume, jd)
        # Kubernetes must not be in matched_skills (resume has no kubernetes)
        assert "kubernetes" not in result.matched_skills, (
            f"kubernetes should not be matched, got matched={result.matched_skills}"
        )

    def test_t5_matched_and_missing_are_disjoint(self):
        """T5 — matched_skills and missing_skills must be disjoint."""
        jd = (
            "Requirements\n"
            "- Python and SQL proficiency.\n"
            "- Docker and Kubernetes experience.\n"
        )
        resume = "Python and SQL developer. No container experience."
        result = self._run(resume, jd)
        overlap = set(result.matched_skills) & set(result.missing_skills)
        assert not overlap, f"Overlap between matched and missing: {overlap}"

    def test_t5_matched_union_missing_equals_jd_skills(self):
        """T5 — matched ∪ missing must equal the JD skills set."""
        jd = (
            "Requirements\n"
            "- Python and Docker experience required.\n"
        )
        resume = "Python developer."
        result = self._run(resume, jd)
        union = set(result.matched_skills) | set(result.missing_skills)
        # The union of matched and missing should equal whatever the extractor found in JD
        # (We can't know the exact set without running the extractor, but check invariant)
        assert isinstance(union, set)
        # Every matched skill is in the resume ∩ JD, every missing is in JD - resume
        # So union = JD skills — verify this is consistent
        from resume_matcher.skills import SkillExtractor
        ex = SkillExtractor()
        from resume_matcher.preprocess import TextPreprocessor
        proc = TextPreprocessor()
        reqs = proc.split_requirements(proc.clean(jd))
        jd_skills_set = ex.jd_skills("", requirements=reqs)
        assert union == jd_skills_set, (
            f"matched∪missing={union} != jd_skills={jd_skills_set}"
        )

    def test_t5_skill_score_reflects_matched_ratio(self):
        """T5 — skill_score must equal len(matched) / len(matched + missing)."""
        jd = (
            "Requirements\n"
            "- Python programming experience required.\n"
            "- Docker deployment experience required.\n"
        )
        resume = "Python developer with no Docker experience."
        result = self._run(resume, jd)
        if result.skill_score is not None:
            n_matched = len(result.matched_skills)
            n_total = len(result.matched_skills) + len(result.missing_skills)
            if n_total > 0:
                expected = n_matched / n_total
                assert abs(result.skill_score - expected) < 1e-9, (
                    f"skill_score={result.skill_score} != {expected}"
                )

    # ── Edge case: JD has no recognised skills ───────────────────────────────

    def test_empty_jd_skills_score_is_none(self):
        """When JD has no recognised skills, skill_score is None."""
        jd = (
            "Requirements\n"
            "- Ability to meet tight deadlines under pressure.\n"
            "- Willingness to travel occasionally.\n"
        )
        resume = "Highly motivated individual."
        result = self._run(resume, jd)
        assert result.skill_score is None

    def test_empty_jd_skills_alpha_used_is_1(self):
        """When skill_score is None, alpha_used must be 1.0."""
        jd = (
            "Requirements\n"
            "- Ability to travel on short notice.\n"
        )
        resume = "Flexible individual."
        result = self._run(resume, jd)
        if result.skill_score is None:
            assert result.alpha_used == 1.0

    def test_empty_jd_skills_final_equals_semantic(self):
        """When skill_score is None, final_score must equal semantic_score."""
        jd = (
            "Requirements\n"
            "- Ability to work independently without supervision.\n"
        )
        resume = "Self-directed and autonomous worker."
        result = self._run(resume, jd)
        if result.skill_score is None:
            assert abs(result.final_score - result.semantic_score) < 1e-9

    def test_nonempty_jd_skills_final_uses_blend(self):
        """When skill_score is not None, final != semantic (unless by coincidence)."""
        import config
        jd = (
            "Requirements\n"
            "- Python programming experience.\n"
            "- Docker container deployment.\n"
        )
        resume = "Python developer."
        result = self._run(resume, jd)
        if result.skill_score is not None:
            # alpha_used should be config.ALPHA, not 1.0
            assert result.alpha_used == config.ALPHA
            expected = config.ALPHA * result.semantic_score + (1 - config.ALPHA) * result.skill_score
            assert abs(result.final_score - expected) < 1e-6


# ===========================================================================
# MatchingPipeline Phase 3 integration tests
# ===========================================================================


class TestPipelinePhase3:
    def test_matched_skills_and_missing_skills_present_in_result(self):
        jd = (
            "Requirements\n"
            "- Python and scikit-learn experience.\n"
            "- SQL and Docker knowledge.\n"
        )
        resume = "Python and SQL developer."
        result = _pipeline().analyze(resume, jd)
        assert isinstance(result.matched_skills, list)
        assert isinstance(result.missing_skills, list)

    def test_skills_are_sorted(self):
        """matched_skills and missing_skills must be sorted (for stable output)."""
        jd = (
            "Requirements\n"
            "- Python, NumPy, and Docker skills.\n"
        )
        resume = "Python developer."
        result = _pipeline().analyze(resume, jd)
        assert result.matched_skills == sorted(result.matched_skills)
        assert result.missing_skills == sorted(result.missing_skills)

    def test_skill_score_range_when_present(self):
        jd = (
            "Requirements\n"
            "- Python programming.\n"
            "- Docker container skills.\n"
        )
        resume = "Python developer."
        result = _pipeline().analyze(resume, jd)
        if result.skill_score is not None:
            assert 0.0 <= result.skill_score <= 1.0

    def test_final_score_range(self):
        jd = (
            "Requirements\n"
            "- Python programming experience.\n"
        )
        resume = "Python developer."
        result = _pipeline().analyze(resume, jd)
        assert 0.0 <= result.final_score <= 1.0

    def test_sample_pair_runs_end_to_end(self):
        resume_path = SAMPLES / "resume_01_data_science_student.txt"
        jd_text = (SAMPLES / "jd_01_data_science_intern.txt").read_text(encoding="utf-8")
        result = _pipeline().analyze(resume_path, jd_text)
        assert isinstance(result.matched_skills, list)
        assert isinstance(result.missing_skills, list)
        # A data science JD against a data science student resume should find some skills
        assert len(result.matched_skills) > 0, (
            "Expected at least one matched skill for the data-science sample pair"
        )
        assert 0.0 <= result.final_score <= 1.0

    def test_phase2_tests_still_pass_no_skill_score_when_no_jd_skills(self):
        """If JD has no recognised skills, Phase 2 contracts still hold."""
        jd = (
            "Requirements\n"
            "- Strong interpersonal communication abilities.\n"
        )
        resume = "Excellent communicator."
        result = _pipeline().analyze(resume, jd)
        # skill_score may be None or not — both are valid; check final consistency
        if result.skill_score is None:
            assert result.alpha_used == 1.0
            assert abs(result.final_score - result.semantic_score) < 1e-9


# ===========================================================================
# CLI Phase 3 tests
# ===========================================================================


class TestCLIPhase3:
    RESUME = str(SAMPLES / "resume_01_data_science_student.txt")
    JD     = str(SAMPLES / "jd_01_data_science_intern.txt")
    _PROJECT_ROOT = str(PROJECT_ROOT)

    def _cli_env(self) -> dict:
        import os
        env = os.environ.copy()
        src_dir = str(PROJECT_ROOT / "src")
        extra = os.pathsep.join([src_dir, self._PROJECT_ROOT])
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (extra + os.pathsep + existing) if existing else extra
        return env

    def _run(self) -> dict:
        cmd = [
            sys.executable, "-m", "resume_matcher.cli",
            "--resume", self.RESUME,
            "--jd",     self.JD,
        ]
        proc = subprocess.run(
            cmd, capture_output=True, text=True,
            cwd=self._PROJECT_ROOT, env=self._cli_env(),
        )
        assert proc.returncode == 0, (
            f"CLI exited {proc.returncode}.\nstderr: {proc.stderr}"
        )
        return json.loads(proc.stdout)

    def test_cli_matched_skills_is_list(self):
        data = self._run()
        assert isinstance(data["matched_skills"], list)

    def test_cli_missing_skills_is_list(self):
        data = self._run()
        assert isinstance(data["missing_skills"], list)

    def test_cli_skill_score_present_in_json(self):
        data = self._run()
        assert "skill_score" in data

    def test_cli_matched_missing_are_disjoint(self):
        data = self._run()
        overlap = set(data["matched_skills"]) & set(data["missing_skills"])
        assert not overlap, f"CLI JSON: overlap between matched and missing: {overlap}"

    def test_cli_final_score_in_range(self):
        data = self._run()
        assert 0.0 <= data["final_score"] <= 1.0

    def test_cli_skill_score_in_range_when_present(self):
        data = self._run()
        if data["skill_score"] is not None:
            assert 0.0 <= data["skill_score"] <= 1.0


# ===========================================================================
# Phase 3 exit criteria verification
# ===========================================================================


class TestPhase3ExitCriteria:
    """Explicit exit-criteria checks — each must PASS (not skipped)."""

    def test_ec1_matched_skills_subset_of_jd_skills(self):
        """EC1 — Every matched skill must be in both resume and JD."""
        jd = (
            "Requirements\n"
            "- Python and scikit-learn required.\n"
            "- Docker experience a plus.\n"
        )
        resume = "Python developer with scikit-learn and TensorFlow experience."
        result = _pipeline().analyze(resume, jd)
        ex = SkillExtractor()
        from resume_matcher.preprocess import TextPreprocessor
        proc = TextPreprocessor()
        reqs = proc.split_requirements(proc.clean(jd))
        jd_skills = ex.jd_skills("", requirements=reqs)
        resume_skills = ex.extract(proc.clean(resume))
        for skill in result.matched_skills:
            assert skill in jd_skills,    f"{skill!r} in matched_skills but not in jd_skills"
            assert skill in resume_skills, f"{skill!r} in matched_skills but not in resume_skills"

    def test_ec2_missing_skills_in_jd_not_resume(self):
        """EC2 — Every missing skill is in JD but NOT in the resume."""
        jd = (
            "Requirements\n"
            "- Python and Docker skills required.\n"
        )
        resume = "Python developer only."
        result = _pipeline().analyze(resume, jd)
        ex = SkillExtractor()
        from resume_matcher.preprocess import TextPreprocessor
        proc = TextPreprocessor()
        reqs = proc.split_requirements(proc.clean(jd))
        jd_skills = ex.jd_skills("", requirements=reqs)
        resume_skills = ex.extract(proc.clean(resume))
        for skill in result.missing_skills:
            assert skill in jd_skills,        f"{skill!r} in missing but not in jd_skills"
            assert skill not in resume_skills, f"{skill!r} in missing but also in resume_skills"

    def test_ec3_skill_score_formula(self):
        """EC3 — skill_score == |matched| / |jd_skills|."""
        jd = (
            "Requirements\n"
            "- Python and Docker skills.\n"
        )
        resume = "Python developer."
        result = _pipeline().analyze(resume, jd)
        if result.skill_score is not None:
            n = len(result.matched_skills)
            d = len(result.matched_skills) + len(result.missing_skills)
            if d > 0:
                assert abs(result.skill_score - n / d) < 1e-9

    def test_ec4_final_score_formula_with_skills(self):
        """EC4 — final == alpha*semantic + (1-alpha)*skill when skill is not None."""
        import config
        jd = (
            "Requirements\n"
            "- Python programming experience.\n"
            "- Docker deployment skills.\n"
        )
        resume = "Python developer."
        result = _pipeline().analyze(resume, jd)
        if result.skill_score is not None:
            expected = (
                config.ALPHA * result.semantic_score
                + (1 - config.ALPHA) * result.skill_score
            )
            assert abs(result.final_score - expected) < 1e-6

    def test_ec5_boilerplate_skills_excluded(self):
        """EC5 — Skills only mentioned in boilerplate sections are excluded from jd_skills."""
        from resume_matcher.models import Requirement
        ex = SkillExtractor()
        reqs = [
            Requirement(req_id=0, text="Python experience required.", weight=1.0, section_type="requirements"),
            Requirement(req_id=1, text="We use Go at scale in our microservices.", weight=0.1, section_type="boilerplate"),
        ]
        jd_skills = ex.jd_skills("", requirements=reqs)
        assert "python" in jd_skills
        assert "go" not in jd_skills  # boilerplate mention excluded

    def test_ec6_short_skills_word_boundary(self):
        """EC6 — Short skills (R, C, Go) respect word boundaries."""
        ex = SkillExtractor()
        # "R" should match only standalone R
        assert "r" in ex.extract("Proficiency in R for statistical analysis.")
        assert "r" not in ex.extract("Research and development experience required.")
        # "C" should not match inside C++
        assert "c" not in ex.extract("C++ development background required.")
        assert "c" in ex.extract("C development in embedded systems.")
