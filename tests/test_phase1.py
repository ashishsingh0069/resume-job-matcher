"""
test_phase1.py
--------------
Phase 1 tests: DocumentParser (M1) and TextPreprocessor (M2).

Covers PRD test IDs:
    T1  – Parse a valid single-column PDF resume.
    T2  – Parse a two-column PDF resume (reading order).
    T3  – Unreadable / empty / no-text PDF → ParsingError; app keeps running.
    T9  – Contact-info removal: e-mail, phone and URLs never appear in output.

Also tests the TextPreprocessor pipeline on the sample TXT files so the
Phase 1 exit criterion ("sample resumes become clean sections and chunks;
sample JDs become weighted requirements") is verified explicitly.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parser():
    from resume_matcher.parser import DocumentParser
    return DocumentParser()


def _preprocessor():
    from resume_matcher.preprocess import TextPreprocessor
    return TextPreprocessor()


# ===========================================================================
# T1 — Single-column PDF: text extracted; sections detected
# ===========================================================================


class TestT1SingleColumnPDF:
    def test_extract_returns_string(self, single_column_pdf):
        text = _parser().extract_text(single_column_pdf)
        assert isinstance(text, str)

    def test_extract_non_empty(self, single_column_pdf):
        text = _parser().extract_text(single_column_pdf)
        assert len(text) > 50, "Expected substantial text from single-column PDF"

    def test_known_content_present(self, single_column_pdf):
        text = _parser().extract_text(single_column_pdf)
        assert "Riya Verma" in text

    def test_skills_keyword_present(self, single_column_pdf):
        text = _parser().extract_text(single_column_pdf)
        assert "Python" in text

    def test_sections_detected(self, single_column_pdf):
        """After parsing + cleaning, split_sections must find known sections."""
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(single_column_pdf)
        clean = proc.clean(raw)
        sections = proc.split_sections(clean)
        # The PDF contains TECHNICAL SKILLS, EXPERIENCE, EDUCATION headings
        assert len(sections) >= 2, f"Expected ≥2 sections, got: {list(sections.keys())}"

    def test_chunks_produced(self, single_column_pdf):
        """chunk_resume must produce at least one Chunk."""
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(single_column_pdf)
        clean = proc.clean(raw)
        sections = proc.split_sections(clean)
        chunks = proc.chunk_resume(sections)
        assert len(chunks) >= 1

    def test_chunk_ids_sequential(self, single_column_pdf):
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(single_column_pdf)
        clean = proc.clean(raw)
        sections = proc.split_sections(clean)
        chunks = proc.chunk_resume(sections)
        ids = [c.chunk_id for c in chunks]
        assert ids == list(range(len(chunks))), "Chunk IDs must be 0-based sequential"

    def test_chunk_sections_valid(self, single_column_pdf):
        """Every chunk's section must be a known canonical name."""
        valid_sections = {
            "skills", "experience", "projects", "education",
            "certifications", "summary", "other",
        }
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(single_column_pdf)
        clean = proc.clean(raw)
        sections = proc.split_sections(clean)
        chunks = proc.chunk_resume(sections)
        for c in chunks:
            assert c.section in valid_sections, (
                f"Unknown section '{c.section}' on chunk {c.chunk_id}"
            )


# ===========================================================================
# T2 — Two-column PDF: left column appears before right column
# ===========================================================================


class TestT2TwoColumnPDF:
    def test_extract_returns_string(self, two_column_pdf):
        text = _parser().extract_text(two_column_pdf)
        assert isinstance(text, str)

    def test_extract_non_empty(self, two_column_pdf):
        text = _parser().extract_text(two_column_pdf)
        assert len(text) > 50

    def test_both_columns_present(self, two_column_pdf):
        """Text from both columns must appear somewhere in the output."""
        text = _parser().extract_text(two_column_pdf)
        assert "LEFT_COL_SKILLS" in text, "Left column marker missing from output"
        assert "RIGHT_COL_EDUCATION" in text, "Right column marker missing from output"

    def test_left_column_before_right_column(self, two_column_pdf):
        """The left column marker must appear BEFORE the right column marker.

        This is the key assertion for T2: the two-column heuristic in
        DocumentParser must read the left column top-to-bottom before the
        right column.
        """
        text = _parser().extract_text(two_column_pdf)
        left_pos = text.index("LEFT_COL_SKILLS")
        right_pos = text.index("RIGHT_COL_EDUCATION")
        assert left_pos < right_pos, (
            f"Left column marker at position {left_pos} is NOT before "
            f"right column marker at position {right_pos}. "
            "The two-column heuristic did not produce the expected reading order."
        )

    def test_chunks_produced_from_two_column(self, two_column_pdf):
        """Full pipeline still produces chunks from a two-column PDF."""
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(two_column_pdf)
        clean = proc.clean(raw)
        sections = proc.split_sections(clean)
        chunks = proc.chunk_resume(sections)
        assert len(chunks) >= 1


# ===========================================================================
# T3 — Unreadable / empty / bad files: ParsingError; no crash
# ===========================================================================


class TestT3ErrorHandling:
    def test_empty_pdf_raises_parsing_error(self, empty_pdf):
        """A PDF with no text layer must raise ParsingError."""
        from resume_matcher.errors import ParsingError
        with pytest.raises(ParsingError) as exc_info:
            _parser().extract_text(empty_pdf)
        msg = str(exc_info.value)
        assert "scanned" in msg.lower() or "readable" in msg.lower(), (
            f"Error message should mention scanned/readable, got: {msg!r}"
        )

    def test_empty_pdf_message_has_next_step(self, empty_pdf):
        """The ParsingError message must include a suggested next step."""
        from resume_matcher.errors import ParsingError
        with pytest.raises(ParsingError) as exc_info:
            _parser().extract_text(empty_pdf)
        msg = str(exc_info.value)
        # PRD §6.2 requires a next step in the message
        assert any(
            kw in msg.lower()
            for kw in ("try", "paste", "text-based", "supported")
        ), f"No next-step guidance in error: {msg!r}"

    def test_bad_binary_file_raises_parsing_error(self, bad_binary_file):
        """A binary file renamed to .pdf must raise ParsingError, not crash."""
        from resume_matcher.errors import ParsingError
        with pytest.raises(ParsingError):
            _parser().extract_text(bad_binary_file)

    def test_bad_binary_does_not_raise_unexpected_exception(self, bad_binary_file):
        """No exception other than ParsingError may propagate to the caller."""
        from resume_matcher.errors import ParsingError
        try:
            _parser().extract_text(bad_binary_file)
        except ParsingError:
            pass  # expected
        except Exception as exc:
            pytest.fail(
                f"extract_text raised unexpected exception type "
                f"{type(exc).__name__}: {exc}"
            )

    def test_empty_bytes_stream_raises_parsing_error(self):
        """A zero-length byte stream labelled as .pdf raises ParsingError."""
        from resume_matcher.errors import ParsingError
        buf = io.BytesIO(b"")
        buf.name = "empty.pdf"
        with pytest.raises(ParsingError):
            _parser().extract_text(buf)

    def test_non_pdf_bytes_stream_raises_parsing_error(self):
        """A random-bytes stream labelled as .pdf raises ParsingError."""
        from resume_matcher.errors import ParsingError
        buf = io.BytesIO(b"\x89PNG\r\n\x1a\nFAKEDATA")
        buf.name = "resume.pdf"
        with pytest.raises(ParsingError):
            _parser().extract_text(buf)

    def test_parsing_error_is_not_system_exit(self, empty_pdf):
        """ParsingError must not propagate as SystemExit or KeyboardInterrupt."""
        from resume_matcher.errors import ParsingError
        try:
            _parser().extract_text(empty_pdf)
        except (SystemExit, KeyboardInterrupt) as exc:
            pytest.fail(f"Raised {type(exc).__name__} instead of ParsingError")
        except ParsingError:
            pass


# ===========================================================================
# T9 — Contact-info removal
# ===========================================================================


CONTACT_SAMPLE = """
John Doe
john.doe@example.com
+91 98765 43210
www.linkedin.com/in/johndoe
https://github.com/johndoe

SUMMARY
Experienced software engineer seeking new opportunities.

EXPERIENCE
Software Engineer, ACME Corp, 2022-2025
- Developed REST APIs using Python and FastAPI.
- Led a team of four engineers.
"""


class TestT9ContactRemoval:
    def test_email_removed(self):
        proc = _preprocessor()
        result = proc.remove_contact_info(CONTACT_SAMPLE)
        assert "john.doe@example.com" not in result

    def test_phone_removed(self):
        proc = _preprocessor()
        result = proc.remove_contact_info(CONTACT_SAMPLE)
        # Digits sequence (phone) should not appear as a block
        assert "98765" not in result

    def test_url_removed(self):
        proc = _preprocessor()
        result = proc.remove_contact_info(CONTACT_SAMPLE)
        assert "linkedin.com" not in result
        assert "github.com" not in result

    def test_https_url_removed(self):
        proc = _preprocessor()
        result = proc.remove_contact_info("Visit https://example.com for details.")
        assert "https://example.com" not in result

    def test_non_contact_content_preserved(self):
        """Removing contact info must not delete the body text."""
        proc = _preprocessor()
        result = proc.remove_contact_info(CONTACT_SAMPLE)
        assert "REST APIs" in result
        assert "Python" in result

    def test_contact_not_in_chunks(self):
        """Email/phone/URL must not appear in any Chunk produced by chunk_resume."""
        proc = _preprocessor()
        # Remove contact info first (as pipeline does)
        clean_raw = proc.remove_contact_info(CONTACT_SAMPLE)
        clean = proc.clean(clean_raw)
        sections = proc.split_sections(clean)
        chunks = proc.chunk_resume(sections)
        for chunk in chunks:
            assert "@" not in chunk.text, (
                f"Email-like content found in chunk {chunk.chunk_id}: {chunk.text!r}"
            )
            assert "linkedin.com" not in chunk.text.lower()
            assert "github.com" not in chunk.text.lower()

    def test_various_email_formats_removed(self):
        proc = _preprocessor()
        text = "Contact: alice+work@sub.domain.org or bob.smith@company.co.uk"
        result = proc.remove_contact_info(text)
        assert "@" not in result

    def test_various_phone_formats_removed(self):
        proc = _preprocessor()
        texts_and_needles = [
            ("+1 (555) 867-5309", "867"),
            ("+44 20 7946 0958", "7946"),
            ("9876543210", "9876543210"),
        ]
        for text, needle in texts_and_needles:
            result = proc.remove_contact_info(text)
            assert needle not in result, (
                f"Phone fragment '{needle}' still present after removal of: {text!r}"
            )

    def test_contact_not_in_requirements(self):
        """Contact info in a JD-like text must not appear in extracted requirements."""
        proc = _preprocessor()
        jd_with_contact = (
            "Apply at jobs@company.com\n\n"
            "Requirements\n"
            "- Proficiency in Python\n"
            "- Experience with SQL\n"
        )
        clean = proc.remove_contact_info(jd_with_contact)
        reqs = proc.split_requirements(clean)
        for req in reqs:
            assert "@" not in req.text


# ===========================================================================
# Phase 1 exit criterion: sample files → sections + chunks / requirements
# ===========================================================================


class TestPhase1ExitCriteria:
    def test_sample_txt_resume_produces_sections(self, sample_resume_txt):
        """Sample resume TXT → at least 3 sections detected."""
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(sample_resume_txt)
        raw = proc.remove_contact_info(raw)
        clean = proc.clean(raw)
        sections = proc.split_sections(clean)
        assert len(sections) >= 3, (
            f"Expected ≥3 sections from sample resume, got: {list(sections.keys())}"
        )

    def test_sample_txt_resume_produces_chunks(self, sample_resume_txt):
        """Sample resume TXT → at least 5 chunks produced."""
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(sample_resume_txt)
        raw = proc.remove_contact_info(raw)
        clean = proc.clean(raw)
        sections = proc.split_sections(clean)
        chunks = proc.chunk_resume(sections)
        assert len(chunks) >= 5, (
            f"Expected ≥5 chunks from sample resume, got {len(chunks)}"
        )

    def test_sample_txt_resume_chunk_min_words(self, sample_resume_txt):
        """No chunk may have fewer than MIN_CHUNK_WORDS words."""
        import config
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(sample_resume_txt)
        raw = proc.remove_contact_info(raw)
        clean = proc.clean(raw)
        sections = proc.split_sections(clean)
        chunks = proc.chunk_resume(sections)
        short = [c for c in chunks if len(c.text.split()) < config.MIN_CHUNK_WORDS]
        assert not short, (
            f"Chunks below MIN_CHUNK_WORDS={config.MIN_CHUNK_WORDS}: "
            + str([(c.chunk_id, c.text) for c in short])
        )

    def test_sample_jd_produces_requirements(self, sample_jd_txt):
        """Sample JD TXT → at least 3 Requirements, each with correct weight."""
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(sample_jd_txt)
        clean = proc.clean(raw)
        reqs = proc.split_requirements(clean)
        assert len(reqs) >= 3, (
            f"Expected ≥3 requirements from sample JD, got {len(reqs)}"
        )

    def test_sample_jd_requirement_weights_valid(self, sample_jd_txt):
        """Every Requirement weight must be one of the REQUIREMENT_WEIGHTS values."""
        import config
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(sample_jd_txt)
        clean = proc.clean(raw)
        reqs = proc.split_requirements(clean)
        valid_weights = set(config.REQUIREMENT_WEIGHTS.values())
        for req in reqs:
            assert req.weight in valid_weights, (
                f"Unexpected weight {req.weight!r} on req {req.req_id}: {req.text!r}"
            )

    def test_sample_jd_has_requirements_section(self, sample_jd_txt):
        """JD 01 has a 'Requirements' heading → at least one req with weight 1.0."""
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(sample_jd_txt)
        clean = proc.clean(raw)
        reqs = proc.split_requirements(clean)
        high_weight = [r for r in reqs if r.weight == 1.0]
        assert high_weight, (
            "No requirements with weight 1.0 found; 'Requirements' section not detected."
        )

    def test_sample_jd_requirement_ids_sequential(self, sample_jd_txt):
        """Requirement IDs must be 0-based sequential integers."""
        parser = _parser()
        proc = _preprocessor()
        raw = parser.extract_text(sample_jd_txt)
        clean = proc.clean(raw)
        reqs = proc.split_requirements(clean)
        ids = [r.req_id for r in reqs]
        assert ids == list(range(len(reqs))), "Requirement IDs must be 0-based sequential"

    def test_all_three_sample_resumes_parse(self):
        """All three synthetic resume TXT files parse without error."""
        samples = Path(__file__).parent.parent / "data" / "samples"
        parser = _parser()
        for name in [
            "resume_01_data_science_student.txt",
            "resume_02_fullstack_developer.txt",
            "resume_03_nlp_engineer.txt",
        ]:
            text = parser.extract_text(samples / name)
            assert len(text) > 100, f"{name}: extracted text too short"

    def test_all_three_sample_jds_parse(self):
        """All three synthetic JD TXT files parse without error."""
        samples = Path(__file__).parent.parent / "data" / "samples"
        parser = _parser()
        proc = _preprocessor()
        for name in [
            "jd_01_data_science_intern.txt",
            "jd_02_backend_engineer.txt",
            "jd_03_ml_nlp_engineer.txt",
        ]:
            text = parser.extract_text(samples / name)
            clean = proc.clean(text)
            reqs = proc.split_requirements(clean)
            assert len(reqs) >= 1, f"{name}: no requirements extracted"
