"""
preprocess.py
-------------
Stage M2: Text preprocessing and chunking.

Class : TextPreprocessor
Public API (PRD §5.3):
    clean(text)              -> str
    remove_contact_info(text)-> str
    split_sections(text)     -> dict[str, str]
    chunk_resume(sections)   -> list[Chunk]
    split_requirements(text) -> list[Requirement]

Pipeline contract for raw_text:
    The caller (MatchingPipeline) must call remove_contact_info() on the
    string returned by DocumentParser.extract_text() BEFORE storing it in
    ResumeDocument.raw_text.  Personal data is therefore never held in any
    named field; it only exists transiently inside extract_text().

Sentence splitting:
    Uses a pure-Python regex splitter (re module only).  No spaCy or native
    DLL dependency — safe under Windows Application Control policies.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import TYPE_CHECKING

import config
from resume_matcher.models import Chunk, Requirement

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compiled regular expressions (module level — compiled once)
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"
)

# Phone: optional leading +, then 7-15 chars that are digits/spaces/dashes/brackets/dots
# Must start and end with a digit or +digit.
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?[\d][\d\s\-\(\)\.]{5,13}\d)(?!\w)"
)

_URL_RE = re.compile(
    r"(?:https?://|www\.)\S+|"
    r"(?:linkedin\.com|github\.com|gitlab\.com|behance\.net|dribbble\.com)"
    r"(?:/\S*)?",
    re.IGNORECASE,
)

# Lines that are only a page number e.g. "2", "Page 2 of 3", "2 / 10"
_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s+\d+\s+of\s+\d+|\d+\s+of\s+\d+|\d+\s*/\s*\d+|\d+)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Bullet markers at start of line
_BULLET_RE = re.compile(r"^\s*(?:[-*•▪◦●]|\d+[.)]\s|[a-zA-Z][.)]\s)\s*\S")

# Allowed characters after symbol-stripping (letters, digits, whitespace, common punct)
_ALLOWED_CHARS_RE = re.compile(
    r"[^a-zA-Z0-9\s.,!?:;()\[\]{}'\"@+#./\-&%*\n]"
)

# Hyphen at end of line (word broken across lines)
_HYPHEN_BREAK_RE = re.compile(r"-\n(\S)")

# Continuation line: starts with 1+ spaces/tabs (soft-wrapped bullet content).
# After clean() collapses whitespace, indentation may be reduced to 1 space.
_CONTINUATION_RE = re.compile(r"^[ \t]+\S")


class TextPreprocessor:
    """Stage M2: Clean, section-detect, chunk, and requirement-extract resume text."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clean(self, text: str) -> str:
        """Apply the full cleaning pipeline to *text*.

        Steps (in order):
        1. Fix hyphenated line breaks.
        2. Remove repeated header/footer lines.
        3. Strip disallowed characters.
        4. Remove page-number lines.
        5. Collapse whitespace.
        """
        text = _HYPHEN_BREAK_RE.sub(r"\1", text)
        text = self._remove_repeated_lines(text)
        text = _ALLOWED_CHARS_RE.sub(" ", text)
        text = _PAGE_NUM_RE.sub("", text)
        text = self._collapse_whitespace(text)
        return text.strip()

    def remove_contact_info(self, text: str) -> str:
        """Remove emails, phone numbers, and URLs from *text*.

        This is called by the pipeline *before* storing raw_text so that
        no personal data is held in any named field.
        """
        text = _EMAIL_RE.sub("[email]", text)
        text = _PHONE_RE.sub("[phone]", text)
        text = _URL_RE.sub("[url]", text)
        return text

    def split_sections(self, text: str) -> dict[str, str]:
        """Detect resume sections and return a mapping from section name to text block.

        Unrecognised lines before the first heading go into an ``"other"`` bucket.
        """
        sections: dict[str, list[str]] = {}
        current_section: str | None = "other"
        buffer: list[str] = []

        for line in text.splitlines():
            heading = self._match_resume_heading(line)
            if heading is not None:
                self._flush(sections, current_section, buffer)
                current_section = heading
                buffer = []
            else:
                buffer.append(line)

        self._flush(sections, current_section, buffer)

        return {
            sec: "\n".join(lines).strip()
            for sec, lines in sections.items()
            if any(l.strip() for l in lines)
        }

    def chunk_resume(self, sections: dict[str, str]) -> list[Chunk]:
        """Convert a sections mapping into an ordered list of Chunk objects."""
        chunks: list[Chunk] = []
        chunk_id = 0

        for section, text in sections.items():
            if not text.strip():
                continue
            if section == "skills":
                raw_pairs = self._chunk_skills(text)
            else:
                raw_pairs = self._chunk_generic(text, section)

            for sec_label, chunk_text in raw_pairs:
                chunk_text = chunk_text.strip()
                if chunk_text:
                    chunks.append(Chunk(
                        chunk_id=chunk_id,
                        section=sec_label,
                        text=chunk_text,
                    ))
                    chunk_id += 1

        return chunks

    def split_requirements(self, jd_text: str) -> list[Requirement]:
        """Parse a job description into weighted Requirement objects.

        Returns an empty list only when *jd_text* is blank.  The caller
        (MatchingPipeline) should raise ``NoRequirementsError`` if the
        returned list is empty.

        Key fix: soft-wrapped bullet continuation lines (indented 2+ spaces)
        are joined back to their parent bullet before splitting, so that
        multi-line bullets like:
            - Demonstrated ability to construct and evaluate text-processing
              workflows from raw data to production-ready output.
        become a single complete requirement instead of being truncated.
        """
        # Step 0: join soft-wrapped continuation lines back to their parent bullet
        jd_text = self._join_continuation_lines(jd_text)

        lines = jd_text.splitlines()
        groups: list[tuple[str, float, list[str]]] = []  # (type, weight, lines)
        current_type = "other"
        current_weight = config.REQUIREMENT_WEIGHTS["other"]
        current_lines: list[str] = []
        heading_found = False

        for line in lines:
            jd_type = self._match_jd_heading(line)
            if jd_type is not None:
                if current_lines:
                    groups.append((current_type, current_weight, current_lines))
                current_type = jd_type
                current_weight = config.REQUIREMENT_WEIGHTS.get(jd_type, 0.5)
                current_lines = []
                heading_found = True
            else:
                current_lines.append(line)

        if current_lines:
            groups.append((current_type, current_weight, current_lines))

        # No headings at all → whole text with weight 0.5
        if not heading_found:
            groups = [("other", 0.5, lines)]

        requirements: list[Requirement] = []
        req_id = 0
        for section_type, weight, group_lines in groups:
            # Skip boilerplate sections entirely — they add noise
            if section_type == "boilerplate":
                continue

            # For "other" (pre-heading content): filter out non-requirement prose.
            # Lines like job titles, company descriptions, and generic statements
            # dilute the score.  Only keep bullet-point lines from "other".
            if section_type == "other":
                bullet_lines = [l for l in group_lines if _BULLET_RE.match(l)]
                if not bullet_lines:
                    # No bullets in the "other" block → skip entirely
                    # (it's likely a job title + company description paragraph)
                    continue
                group_lines = bullet_lines

            texts = self._extract_req_texts(group_lines)
            for txt in texts:
                txt = txt.strip()
                if len(txt.split()) >= config.MIN_REQUIREMENT_WORDS:
                    requirements.append(
                        Requirement(
                            req_id=req_id,
                            text=txt,
                            weight=weight,
                            section_type=section_type,
                        )
                    )
                    req_id += 1

        return requirements

    # ------------------------------------------------------------------
    # Heading detection
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise_heading(line: str) -> str:
        """Lowercase, strip punctuation, collapse whitespace."""
        normed = re.sub(r"[^\w\s]", "", line.strip()).lower()
        return " ".join(normed.split())

    def _match_resume_heading(self, line: str) -> str | None:
        """Return the canonical section name if *line* is a resume heading, else None."""
        normed = self._normalise_heading(line)
        words = normed.split()
        if not words or len(words) > 4:
            return None
        for section, keywords in config.RESUME_HEADINGS.items():
            if normed in {kw.lower() for kw in keywords}:
                return section
        return None

    def _match_jd_heading(self, line: str) -> str | None:
        """Return the JD section_type if *line* is a JD heading, else None.

        JD headings may be up to 6 words (e.g. 'what we are looking for').
        """
        normed = self._normalise_heading(line)
        words = normed.split()
        if not words or len(words) > 6:
            return None
        return config.JD_HEADINGS.get(normed)

    # ------------------------------------------------------------------
    # Chunking helpers
    # ------------------------------------------------------------------

    def _chunk_skills(self, text: str) -> list[tuple[str, str]]:
        """Chunk the skills section: one chunk per non-blank line + full text."""
        results: list[tuple[str, str]] = []
        full_stripped = text.strip()
        if full_stripped and len(full_stripped.split()) >= config.MIN_CHUNK_WORDS:
            results.append(("skills", full_stripped))
        for line in text.splitlines():
            line = line.strip()
            if line and len(line.split()) >= config.MIN_CHUNK_WORDS:
                if line != full_stripped:  # avoid duplicate of full-text chunk
                    results.append(("skills", line))
        return results

    def _chunk_generic(self, text: str, section: str) -> list[tuple[str, str]]:
        """Chunk a non-skills section into bullets and/or sentences."""
        results: list[tuple[str, str]] = []
        prose_buf: list[str] = []

        for line in text.splitlines():
            if _BULLET_RE.match(line):
                # Flush accumulated prose first
                if prose_buf:
                    results.extend(self._prose_to_chunks(
                        " ".join(prose_buf), section
                    ))
                    prose_buf = []
                bullet_text = re.sub(r"^\s*[-*•▪◦●\d.a-zA-Z)]+\s*", "", line).strip()
                results.extend(self._size_limit_chunks(bullet_text, section))
            else:
                stripped = line.strip()
                if stripped:
                    prose_buf.append(stripped)

        if prose_buf:
            results.extend(self._prose_to_chunks(" ".join(prose_buf), section))

        return results

    def _prose_to_chunks(self, text: str, section: str) -> list[tuple[str, str]]:
        """Split prose text into sentence-level chunks."""
        chunks: list[tuple[str, str]] = []
        for sent in self._sentences(text):
            chunks.extend(self._size_limit_chunks(sent, section))
        return chunks

    def _size_limit_chunks(self, text: str, section: str) -> list[tuple[str, str]]:
        """Enforce MIN/MAX word counts on a single candidate chunk."""
        text = text.strip()
        words = text.split()
        if len(words) < config.MIN_CHUNK_WORDS:
            return []
        if len(words) <= config.MAX_CHUNK_WORDS:
            return [(section, text)]
        # Too long: split at sentence then comma boundaries
        parts = self._split_long_text(text)
        return [
            (section, p)
            for p in parts
            if len(p.split()) >= config.MIN_CHUNK_WORDS
        ]

    @staticmethod
    def _split_long_text(text: str) -> list[str]:
        """Split an overly-long string at sentence then comma boundaries."""
        # Try sentences first (simple period split)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) > 1:
            return [s.strip() for s in sentences if s.strip()]
        # Fall back to comma split
        parts = [p.strip() for p in text.split(",") if p.strip()]
        return parts if parts else [text]

    # ------------------------------------------------------------------
    # Requirement extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _join_continuation_lines(text: str) -> str:
        """Join soft-wrapped bullet continuation lines to their parent bullet.

        Problem: JDs often break long bullet points across lines with indentation:
            - Demonstrated ability to construct and evaluate text-processing workflows from
              raw data to production-ready output.  (Note: ...)

        Without joining, the parser creates a truncated requirement ending
        in "workflows from" and discards "raw data to production-ready output."

        Fix: any line that starts with 2+ spaces/tabs and is NOT itself a new
        bullet is treated as a continuation of the previous line and merged with
        a single space.
        """
        lines = text.splitlines()
        result: list[str] = []
        for line in lines:
            if result and _CONTINUATION_RE.match(line) and not _BULLET_RE.match(line):
                # Merge continuation onto previous line
                result[-1] = result[-1].rstrip() + " " + line.strip()
            else:
                result.append(line)
        return "\n".join(result)

    def _extract_req_texts(self, lines: list[str]) -> list[str]:
        """Extract requirement text items from a block of JD lines.

        If there are any bullet-point lines, each bullet becomes one requirement.
        Otherwise the joined text is split into sentences.
        """
        bullets = [
            re.sub(r"^\s*[-*•▪◦●\d.a-zA-Z)]+\s*", "", l).strip()
            for l in lines
            if _BULLET_RE.match(l)
        ]
        if bullets:
            return [b for b in bullets if b]

        joined = " ".join(l.strip() for l in lines if l.strip())
        if not joined:
            return []
        return self._sentences(joined)

    # ------------------------------------------------------------------
    # Section flushing
    # ------------------------------------------------------------------

    @staticmethod
    def _flush(
        sections: dict[str, list[str]],
        section: str | None,
        buffer: list[str],
    ) -> None:
        """Append *buffer* lines into *sections[section]*."""
        if section is not None and buffer:
            sections.setdefault(section, []).extend(buffer)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    # Sentence-terminal punctuation followed by whitespace and an uppercase letter
    _SENT_RE = re.compile(r'(?<=[.!?])["\')]*\s+(?=[A-Z])')

    def _sentences(self, text: str) -> list[str]:
        """Split *text* into sentences using a pure-Python regex (no spaCy needed).

        Replaces the spaCy sentencizer to avoid loading native DLLs that may be
        blocked by Windows Application Control policies.
        """
        parts = self._SENT_RE.split(text)
        return [p.strip() for p in parts if p.strip()]

    @staticmethod
    def _remove_repeated_lines(text: str) -> str:
        """Remove lines that appear ≥2 times and are ≤10 words (header/footer heuristic)."""
        lines = text.splitlines()
        counts: Counter[str] = Counter(
            l.strip() for l in lines if l.strip()
        )
        kept = []
        for line in lines:
            stripped = line.strip()
            if stripped and counts[stripped] >= 2 and len(stripped.split()) <= 10:
                continue
            kept.append(line)
        return "\n".join(kept)

    @staticmethod
    def _collapse_whitespace(text: str) -> str:
        """Collapse multiple spaces/tabs; keep at most two consecutive newlines."""
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text
