"""
test_scaffold.py
----------------
Phase 0 exit-criteria tests.

These tests verify that:
  1. The package is importable.
  2. All dataclasses are importable and instantiable with expected fields.
  3. All custom exception classes are importable and behave as exceptions.
  4. config.py exposes all required keys with the correct types.

No external libraries (sentence-transformers, spaCy, PyMuPDF …) are imported
here; this suite must pass on a fresh environment where only the packages in
requirements.txt have been installed.
"""

import importlib
import json
import pathlib
import pytest


# ---------------------------------------------------------------------------
# 1. Package importability
# ---------------------------------------------------------------------------

def test_package_imports():
    """resume_matcher package can be imported without errors."""
    import resume_matcher  # noqa: F401


def test_package_version():
    """resume_matcher.__version__ is a non-empty string."""
    import resume_matcher
    assert isinstance(resume_matcher.__version__, str)
    assert resume_matcher.__version__


# ---------------------------------------------------------------------------
# 2. Data models
# ---------------------------------------------------------------------------

def test_models_importable():
    from resume_matcher import models  # noqa: F401


def test_chunk_fields():
    from resume_matcher.models import Chunk
    c = Chunk(chunk_id=0, section="experience", text="Built ML pipelines.")
    assert c.chunk_id == 0
    assert c.section == "experience"
    assert c.text == "Built ML pipelines."


def test_resume_document_defaults():
    from resume_matcher.models import ResumeDocument
    doc = ResumeDocument(file_name="cv.pdf", raw_text="hello", clean_text="hello")
    assert doc.sections == {}
    assert doc.chunks == []


def test_requirement_fields():
    from resume_matcher.models import Requirement
    r = Requirement(req_id=1, text="Python proficiency", weight=1.0, section_type="requirements")
    assert r.weight == 1.0


def test_job_description_defaults():
    from resume_matcher.models import JobDescription
    jd = JobDescription(text="Some job text.")
    assert jd.requirements == []


def test_evidence_fields():
    from resume_matcher.models import Evidence, Requirement, Chunk
    req = Requirement(req_id=0, text="Use Python", weight=1.0, section_type="requirements")
    chunk = Chunk(chunk_id=0, section="experience", text="I used Python daily.")
    ev = Evidence(requirement=req, best_chunk=chunk, similarity=0.82, label="well covered")
    assert ev.label == "well covered"
    assert 0.0 <= ev.similarity <= 1.0


def test_evidence_no_chunk():
    """best_chunk may be None when there are no resume chunks."""
    from resume_matcher.models import Evidence, Requirement
    req = Requirement(req_id=0, text="Use Go", weight=1.0, section_type="requirements")
    ev = Evidence(requirement=req, best_chunk=None, similarity=0.0, label="not covered")
    assert ev.best_chunk is None


def test_match_result_defaults():
    from resume_matcher.models import MatchResult
    mr = MatchResult(
        final_score=0.718,
        semantic_score=0.697,
        skill_score=0.75,
        alpha_used=0.6,
    )
    assert mr.matched_skills == []
    assert mr.missing_skills == []
    assert mr.evidence == []
    assert mr.baseline_score is None


def test_match_result_none_skill_score():
    """skill_score may be None when the JD has no recognised skills."""
    from resume_matcher.models import MatchResult
    mr = MatchResult(
        final_score=0.65,
        semantic_score=0.65,
        skill_score=None,
        alpha_used=1.0,
    )
    assert mr.skill_score is None
    assert mr.alpha_used == 1.0


# ---------------------------------------------------------------------------
# 3. Custom exceptions
# ---------------------------------------------------------------------------

def test_errors_importable():
    from resume_matcher import errors  # noqa: F401


def test_parsing_error_is_exception():
    from resume_matcher.errors import ParsingError
    err = ParsingError("Scanned image.")
    assert isinstance(err, Exception)
    assert str(err) == "Scanned image."


def test_empty_input_error_is_exception():
    from resume_matcher.errors import EmptyInputError
    err = EmptyInputError("Please paste the job description.")
    assert isinstance(err, Exception)


def test_no_requirements_error_is_exception():
    from resume_matcher.errors import NoRequirementsError
    err = NoRequirementsError("No requirements found.")
    assert isinstance(err, Exception)


def test_errors_are_distinct():
    """All three error classes are independent; catching one does not catch others."""
    from resume_matcher.errors import ParsingError, EmptyInputError, NoRequirementsError
    with pytest.raises(EmptyInputError):
        raise EmptyInputError("empty")
    # Verify ParsingError does NOT catch EmptyInputError
    with pytest.raises(EmptyInputError):
        try:
            raise EmptyInputError("x")
        except ParsingError:
            pass  # should not reach here


# ---------------------------------------------------------------------------
# 4. Configuration
# ---------------------------------------------------------------------------

def test_config_importable():
    import config  # noqa: F401


def test_config_alpha():
    import config
    assert isinstance(config.ALPHA, float)
    assert 0.0 < config.ALPHA < 1.0


def test_config_thresholds_ordered():
    import config
    assert config.THRESHOLD_PARTLY < config.THRESHOLD_WELL


def test_config_requirement_weights_keys():
    import config
    required_keys = {"requirements", "responsibilities", "preferred", "other", "boilerplate"}
    assert required_keys.issubset(config.REQUIREMENT_WEIGHTS.keys())


def test_config_resume_headings_sections():
    import config
    required_sections = {"skills", "experience", "projects", "education", "certifications", "summary"}
    assert required_sections.issubset(config.RESUME_HEADINGS.keys())


def test_config_jd_headings_non_empty():
    import config
    assert len(config.JD_HEADINGS) > 0


def test_config_chunk_limits():
    import config
    assert config.MIN_CHUNK_WORDS < config.MAX_CHUNK_WORDS


def test_config_embedding_model_name():
    import config
    assert "all-MiniLM-L6-v2" in config.EMBEDDING_MODEL_NAME


# ---------------------------------------------------------------------------
# 5. Skill dictionary
# ---------------------------------------------------------------------------

def test_skills_json_exists():
    """data/skills.json exists relative to the project root."""
    project_root = pathlib.Path(__file__).parent.parent
    skills_path = project_root / "data" / "skills.json"
    assert skills_path.exists(), f"skills.json not found at {skills_path}"


def test_skills_json_valid():
    """skills.json parses as valid JSON."""
    project_root = pathlib.Path(__file__).parent.parent
    skills_path = project_root / "data" / "skills.json"
    data = json.loads(skills_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)


def test_skills_json_schema():
    """Each entry has 'category' (str) and 'aliases' (list)."""
    project_root = pathlib.Path(__file__).parent.parent
    skills_path = project_root / "data" / "skills.json"
    data = json.loads(skills_path.read_text(encoding="utf-8"))
    for skill, meta in data.items():
        assert "category" in meta, f"Missing 'category' for skill '{skill}'"
        assert "aliases" in meta, f"Missing 'aliases' for skill '{skill}'"
        assert isinstance(meta["aliases"], list), f"'aliases' must be a list for skill '{skill}'"


def test_skills_json_minimum_count():
    """Starter dictionary contains at least 80 skills."""
    project_root = pathlib.Path(__file__).parent.parent
    skills_path = project_root / "data" / "skills.json"
    data = json.loads(skills_path.read_text(encoding="utf-8"))
    assert len(data) >= 80, f"Expected ≥80 skills, found {len(data)}"


# ---------------------------------------------------------------------------
# 6. Sample data
# ---------------------------------------------------------------------------

def test_sample_resumes_exist():
    """All three synthetic resume text files are present."""
    project_root = pathlib.Path(__file__).parent.parent
    samples = project_root / "data" / "samples"
    for name in [
        "resume_01_data_science_student.txt",
        "resume_02_fullstack_developer.txt",
        "resume_03_nlp_engineer.txt",
    ]:
        assert (samples / name).exists(), f"Sample resume missing: {name}"


def test_sample_jds_exist():
    """All three synthetic job description text files are present."""
    project_root = pathlib.Path(__file__).parent.parent
    samples = project_root / "data" / "samples"
    for name in [
        "jd_01_data_science_intern.txt",
        "jd_02_backend_engineer.txt",
        "jd_03_ml_nlp_engineer.txt",
    ]:
        assert (samples / name).exists(), f"Sample JD missing: {name}"


def test_sample_files_non_empty():
    """Sample files contain at least 200 characters each."""
    project_root = pathlib.Path(__file__).parent.parent
    samples = project_root / "data" / "samples"
    for path in samples.glob("*.txt"):
        content = path.read_text(encoding="utf-8")
        assert len(content) >= 200, f"{path.name} is too short ({len(content)} chars)"
