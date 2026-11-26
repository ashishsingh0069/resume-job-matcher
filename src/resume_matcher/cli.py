"""
cli.py
------
Command-line entry point for the resume-matcher pipeline (FR-21).

Usage:
    python -m resume_matcher.cli --resume <path> --jd <path> [options]

Output:
    JSON printed to stdout (keys defined in PRD §15).

Options:
    --resume    PATH   Path to the resume file (.pdf, .docx, or .txt).
    --jd        PATH   Path to the job description text file.
    --baseline         Include the TF-IDF keyword baseline score (Phase 5+).
    --log-level LEVEL  Logging verbosity for stderr (default: WARNING).

Exit codes:
    0  Success.
    1  User-facing error (file not found, unreadable file, empty input, etc.).
    2  Unexpected internal error.

Example:
    python -m resume_matcher.cli \\
        --resume data/samples/resume_01_data_science_student.txt \\
        --jd data/samples/jd_01_data_science_intern.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from resume_matcher.errors import EmptyInputError, NoRequirementsError, ParsingError
from resume_matcher.models import MatchResult
from resume_matcher.pipeline import MatchingPipeline

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="resume_matcher.cli",
        description=(
            "Analyse a resume against a job description and print results as JSON."
        ),
    )
    p.add_argument(
        "--resume", required=True, metavar="PATH",
        help="Path to the resume file (.pdf, .docx, or .txt).",
    )
    p.add_argument(
        "--jd", required=True, metavar="PATH",
        help="Path to the job description text file.",
    )
    p.add_argument(
        "--baseline", action="store_true", default=False,
        help="Include the TF-IDF keyword baseline score (Phase 5+).",
    )
    p.add_argument(
        "--log-level", default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        metavar="LEVEL",
        help="Logging level for stderr output (default: WARNING).",
    )
    return p


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _serialise_result(result: MatchResult) -> dict:
    """Convert a MatchResult to a JSON-serialisable dict.

    Shape matches the illustrative example in PRD §15.
    """
    evidence_list = [
        {
            "requirement":          ev.requirement.text,
            "weight":               ev.requirement.weight,
            "section_type":         ev.requirement.section_type,
            "best_chunk":           ev.best_chunk.text if ev.best_chunk else None,
            "best_chunk_section":   ev.best_chunk.section if ev.best_chunk else None,
            "similarity":           ev.similarity,
            "label":                ev.label,
        }
        for ev in result.evidence
    ]
    return {
        "final_score":      result.final_score,
        "final_score_pct":  round(result.final_score * 100),
        "semantic_score":   result.semantic_score,
        "skill_score":      result.skill_score,
        "alpha_used":       result.alpha_used,
        "matched_skills":   result.matched_skills,
        "missing_skills":   result.missing_skills,
        "baseline_score":   result.baseline_score,
        "evidence":         evidence_list,
    }


def _error_json(message: str) -> str:
    return json.dumps({"error": message})


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run pipeline, print JSON.  Returns an exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )

    resume_path = Path(args.resume)
    jd_path     = Path(args.jd)

    # ── Validate paths ──────────────────────────────────────────────────
    if not resume_path.exists():
        print(_error_json(f"Resume file not found: {args.resume}"))
        return 1
    if not jd_path.exists():
        print(_error_json(f"JD file not found: {args.jd}"))
        return 1

    jd_text = jd_path.read_text(encoding="utf-8")

    # ── Run pipeline ────────────────────────────────────────────────────
    try:
        pipeline = MatchingPipeline()
        result = pipeline.analyze(
            resume_input=resume_path,
            jd_text=jd_text,
            with_baseline=args.baseline,
        )
        print(json.dumps(_serialise_result(result), indent=2, ensure_ascii=False))
        return 0

    except (ParsingError, EmptyInputError, NoRequirementsError) as exc:
        print(_error_json(str(exc)))
        return 1

    except Exception:
        logger.exception("Unexpected error during analysis")
        print(_error_json(
            "An unexpected internal error occurred. "
            "Run with --log-level DEBUG for details."
        ))
        return 2


if __name__ == "__main__":
    sys.exit(main())
