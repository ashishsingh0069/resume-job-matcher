"""
conftest.py
-----------
Session-scoped pytest fixtures for Phase 1 tests.

All PDF files are generated programmatically using PyMuPDF so that the test
suite has no dependency on external binary assets and can run on any machine
that has the project's requirements installed.

All synthetic content is invented; no real person's data is used.
"""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FIXTURES_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# PDF fixture factories
# ---------------------------------------------------------------------------


def _make_single_column_pdf(path: Path) -> None:
    """Create a simple single-column resume-like PDF."""
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4

    # All content in a single left-aligned column starting at x=50
    lines = [
        (50, 55,  "Riya Verma"),
        (50, 80,  "SUMMARY"),
        (50, 100, "Motivated data science student with Python and ML skills."),
        (50, 125, "TECHNICAL SKILLS"),
        (50, 145, "Python, NumPy, Pandas, Scikit-learn, SQL, Git"),
        (50, 170, "EXPERIENCE"),
        (50, 190, "Data Analyst Intern, TechCorp, 2025"),
        (50, 210, "- Analysed sales data using Python and Pandas."),
        (50, 230, "- Built dashboards for weekly reporting."),
        (50, 255, "EDUCATION"),
        (50, 275, "B.Tech Computer Science, XYZ University, 2027"),
        (50, 295, "CGPA: 8.6 / 10"),
    ]
    for x, y, text in lines:
        page.insert_text((x, y), text, fontsize=11)

    doc.save(str(path))
    doc.close()


def _make_two_column_pdf(path: Path) -> None:
    """Create a two-column resume PDF.

    Left column  (x0 ≈ 50, inside the left-third threshold ≈198):
        SKILLS, CERTIFICATIONS sections.
    Right column (x0 ≈ 320, past the right-half threshold ≈298):
        EDUCATION, EXPERIENCE sections.

    The correctness criterion for T2: after parsing, the left-column marker
    phrase 'LEFT_COL_SKILLS' must appear BEFORE the right-column marker
    phrase 'RIGHT_COL_EDUCATION' in the extracted text.
    """
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    # Left column: x0 = 50 (< 595/3 ≈ 198)
    left_rect = fitz.Rect(50, 50, 265, 750)
    left_text = (
        "LEFT_COL_SKILLS\n"
        "SKILLS\n"
        "Python, Machine Learning, SQL\n"
        "TensorFlow, Docker, Git\n"
        "\n"
        "CERTIFICATIONS\n"
        "AWS Cloud Practitioner, 2024\n"
        "Google Data Analytics, 2025\n"
    )

    # Right column: x0 = 315 (>= 595/2 ≈ 298)
    right_rect = fitz.Rect(315, 50, 545, 750)
    right_text = (
        "RIGHT_COL_EDUCATION\n"
        "EDUCATION\n"
        "B.Tech Computer Science\n"
        "ABC University, 2026\n"
        "\n"
        "EXPERIENCE\n"
        "ML Intern, DataFlow Inc, 2025\n"
        "Built predictive models with scikit-learn.\n"
    )

    page.insert_textbox(left_rect, left_text, fontsize=11)
    page.insert_textbox(right_rect, right_text, fontsize=11)

    doc.save(str(path))
    doc.close()


def _make_empty_pdf(path: Path) -> None:
    """Create a PDF with one blank page (no text layer)."""
    import fitz

    doc = fitz.open()
    doc.new_page()
    doc.save(str(path))
    doc.close()


def _make_bad_file(path: Path) -> None:
    """Write a binary file that is not a valid PDF (given a .pdf extension).

    Using a .pdf extension ensures DocumentParser._extract_pdf() is called,
    which will reject the invalid content and raise ParsingError.  A non-PDF
    extension would route to _extract_plain(), which reads any byte sequence
    as latin-1 and would never raise ParsingError.
    """
    path.write_bytes(b"NOT_A_PDF\x00\x01\x02\x03garbage_content_for_testing")


# ---------------------------------------------------------------------------
# Session-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def single_column_pdf() -> Path:
    path = FIXTURES_DIR / "single_column.pdf"
    if not path.exists():
        _make_single_column_pdf(path)
    return path


@pytest.fixture(scope="session")
def two_column_pdf() -> Path:
    path = FIXTURES_DIR / "two_column.pdf"
    if not path.exists():
        _make_two_column_pdf(path)
    return path


@pytest.fixture(scope="session")
def empty_pdf() -> Path:
    path = FIXTURES_DIR / "empty.pdf"
    if not path.exists():
        _make_empty_pdf(path)
    return path


@pytest.fixture(scope="session")
def bad_binary_file() -> Path:
    """A .pdf-named file filled with garbage bytes — must cause ParsingError."""
    path = FIXTURES_DIR / "bad_file.pdf"   # .pdf so the parser routes through _extract_pdf
    if not path.exists():
        _make_bad_file(path)
    return path


@pytest.fixture(scope="session")
def sample_resume_txt() -> Path:
    """Path to the synthetic data-science-student resume."""
    return (
        Path(__file__).parent.parent / "data" / "samples"
        / "resume_01_data_science_student.txt"
    )


@pytest.fixture(scope="session")
def sample_jd_txt() -> Path:
    """Path to the synthetic data-science-intern JD."""
    return (
        Path(__file__).parent.parent / "data" / "samples"
        / "jd_01_data_science_intern.txt"
    )
