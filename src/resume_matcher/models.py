"""
models.py
---------
Dataclass definitions for all data objects that flow through the pipeline.

These are the canonical data models; every stage reads from and produces
instances of these classes.  No business logic lives here.

Design note: raw_text in ResumeDocument already has contact info removed
(see §FR-6 and the author's decision note).  Personal data is never held
in memory beyond the parse-and-clean step.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    """A single unit of resume text used for similarity comparison.

    Attributes:
        chunk_id:  Zero-based index assigned during chunking.
        section:   Which resume section this chunk belongs to.
                   One of: "skills" | "experience" | "projects" |
                   "education" | "certifications" | "summary" | "other".
        text:      The (clean, contact-info-free) text of the chunk.
    """

    chunk_id: int
    section: str
    text: str


@dataclass
class ResumeDocument:
    """All structured data derived from one resume.

    Attributes:
        file_name:   Original filename, or "<pasted>" for pasted text.
        raw_text:    Full extracted text *after* contact-info removal.
                     (Personal data is stripped at parse time; this field
                     is therefore safe to pass between pipeline stages.)
        clean_text:  raw_text after noise-cleaning (whitespace, symbols, etc.).
        sections:    Mapping from section name to its full text block.
        chunks:      Ordered list of Chunk objects produced by the chunker.
    """

    file_name: str
    raw_text: str
    clean_text: str
    sections: dict[str, str] = field(default_factory=dict)
    chunks: list[Chunk] = field(default_factory=list)


@dataclass
class Requirement:
    """One line of a job description that the candidate must satisfy.

    Attributes:
        req_id:       Zero-based index assigned during JD parsing.
        text:         The requirement text.
        weight:       Importance weight (from config.REQUIREMENT_WEIGHTS).
        section_type: Semantic category of the JD section this came from.
                      One of: "requirements" | "responsibilities" |
                      "preferred" | "other" | "boilerplate".
    """

    req_id: int
    text: str
    weight: float
    section_type: str


@dataclass
class JobDescription:
    """Structured representation of a job description.

    Attributes:
        text:         The raw (cleaned) text of the entire JD.
        requirements: Ordered list of Requirement objects extracted from the JD.
    """

    text: str
    requirements: list[Requirement] = field(default_factory=list)


@dataclass
class Evidence:
    """Links one requirement to the best-matching resume chunk.

    Attributes:
        requirement:  The Requirement being evaluated.
        best_chunk:   The Chunk that scored highest, or None if no chunks exist.
        similarity:   Cosine similarity value, clipped to [0, 1].
        label:        Coverage label: "well covered" | "partly covered" | "not covered".
    """

    requirement: Requirement
    best_chunk: Chunk | None
    similarity: float  # clipped to [0, 1]
    label: str  # "well covered" | "partly covered" | "not covered"


@dataclass
class MatchResult:
    """The complete output of one resume-vs-job-description analysis.

    Attributes:
        final_score:    Combined score in [0, 1].  Display as round(x * 100)%.
        semantic_score: Weighted-average embedding similarity in [0, 1].
        skill_score:    Fraction of JD skills found in the resume, or None
                        if the JD contains no recognised skills.
        alpha_used:     The alpha value actually applied (may differ from
                        config.ALPHA when skill_score is None).
        matched_skills: Canonical skill names present in both resume and JD.
        missing_skills: Canonical skill names required by the JD but absent
                        from the resume.
        evidence:       Per-requirement Evidence objects (same order as JD).
        baseline_score: TF-IDF cosine score, or None if not requested.
    """

    final_score: float
    semantic_score: float
    skill_score: float | None
    alpha_used: float
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    baseline_score: float | None = None
