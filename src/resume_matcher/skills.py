"""
skills.py
---------
Stage M3-b: Skill extraction using pure-Python regex matching.

Class : SkillExtractor
Public API (PRD §5.6):
    extract(text)           -> set[str]  (canonical skill names)
    jd_skills(jd, sections) -> set[str]  (non-boilerplate JD skills only)
    skill_score(resume_skills, jd_skills) -> float | None

Design decisions (recorded here for auditability):
    1. Skills come exclusively from data/skills.json. No fuzzy matching.
       Aliases in skills.json cover all accepted variants.

    2. Two-pass matching strategy:
       a. SHORT skills (< 3 characters: R, C, Go, …):
          Matched via regex with word boundaries (\\b) against the ORIGINAL
          (case-preserving) text.  Only the exact case listed in skills.json
          as the canonical name or its aliases is accepted.
          This prevents "R" matching inside "Research" and "C" matching
          inside "C++" or "C#" (which are separate dictionary entries).
       b. ALL OTHER skills:
          Matched via compiled regex (word-boundary, case-insensitive) on the
          lowercased text.  This replaces the spaCy PhraseMatcher with a pure
          Python solution that has no native-DLL dependency — required because
          Windows Application Control policies may block spaCy's .pyd files.

    3. JD skill extraction scope (author decision, confirmed by user):
       Skills are extracted only from NON-BOILERPLATE sections
       (requirements, responsibilities, preferred, other).
       Boilerplate sections ("About us", "Benefits", etc.) are excluded so
       a candidate is not penalised for skills mentioned incidentally.

    4. Resume skill extraction: the entire resume text is used (all sections).

    5. skill_score = |resume_skills ∩ jd_skills| / |jd_skills|.
       If |jd_skills| == 0 → skill_score is None; final = semantic, alpha_used=1.0.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import NamedTuple

import config

logger = logging.getLogger(__name__)

# Sections excluded when extracting skills from a JD (author decision confirmed)
_BOILERPLATE_SECTIONS: frozenset[str] = frozenset({"boilerplate"})


class _SkillEntry(NamedTuple):
    canonical: str     # canonical name (lower-case key in skills.json)
    is_short: bool     # True when len(canonical) < 3
    patterns: list[str]  # all surface forms: canonical + aliases (lower-cased)
    case_patterns: list[str]  # original-case forms (for exact-case short matching)


class SkillExtractor:
    """Stage M3-b: Extract canonical skill names from free text.

    Args:
        skills_path: Path to skills.json.  Defaults to ``config.SKILLS_PATH``.
    """

    def __init__(self, skills_path: str | Path | None = None) -> None:
        path = Path(skills_path or config.SKILLS_PATH)
        self._entries: list[_SkillEntry] = self._load(path)
        self._long_patterns = self._build_long_patterns()
        self._short_patterns = self._build_short_patterns()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, text: str) -> set[str]:
        """Return the set of canonical skill names found in *text*.

        The full text is searched (all sections).  Use :meth:`jd_skills` to
        restrict to non-boilerplate JD sections.

        Args:
            text: Any plain-text string (resume or JD body).

        Returns:
            Set of canonical skill name strings (lower-case, as in skills.json).
        """
        found: set[str] = set()
        # Pass 1: short skills (regex, case-sensitive, word-boundary)
        for canonical, pattern in self._short_patterns:
            if pattern.search(text):
                found.add(canonical)
        # Pass 2: all other skills (pure-Python regex, case-insensitive)
        lower_text = text.lower()
        for canonical, pattern in self._long_patterns:
            if pattern.search(lower_text):
                found.add(canonical)
        return found

    def jd_skills(
        self,
        jd_text: str,
        requirements: list | None = None,
    ) -> set[str]:
        """Extract skills from the non-boilerplate parts of a JD.

        Two approaches are supported:
        - If *requirements* is provided (a list of :class:`Requirement` objects),
          skills are extracted from the text of requirements whose
          ``section_type`` is not in ``_BOILERPLATE_SECTIONS``.
        - Otherwise *jd_text* is used in full (fallback).

        Args:
            jd_text:      The complete cleaned JD text (fallback if no reqs).
            requirements: Optional list of Requirement objects from the parser.

        Returns:
            Set of canonical skill name strings found in non-boilerplate text.
        """
        if requirements:
            # Filter to non-boilerplate requirements only
            eligible_text = "\n".join(
                r.text
                for r in requirements
                if r.section_type not in _BOILERPLATE_SECTIONS
            )
            if eligible_text.strip():
                return self.extract(eligible_text)
        # Fallback: full JD text
        return self.extract(jd_text)

    @staticmethod
    def skill_score(
        resume_skills: set[str],
        jd_skills: set[str],
    ) -> float | None:
        """Compute the skill coverage score.

        Formula (PRD §5.6):
            skill_score = |resume_skills ∩ jd_skills| / |jd_skills|

        Args:
            resume_skills: Canonical skills found in the resume.
            jd_skills:     Canonical skills required by the JD (non-boilerplate).

        Returns:
            Float in [0, 1], or ``None`` if the JD has no recognised skills.
        """
        if not jd_skills:
            return None
        return len(resume_skills & jd_skills) / len(jd_skills)

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load(path: Path) -> list[_SkillEntry]:
        """Parse skills.json into a list of _SkillEntry objects."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            logger.error("skills.json not found at %s", path)
            return []
        except json.JSONDecodeError as exc:
            logger.error("skills.json is malformed: %s", exc)
            return []

        entries: list[_SkillEntry] = []
        for canonical, info in data.items():
            aliases: list[str] = info.get("aliases", [])
            # All surface forms (canonical + aliases) in their original case
            all_original = [canonical] + aliases
            # Lower-cased surface forms for PhraseMatcher
            lower_forms = [f.lower() for f in all_original]
            is_short = len(canonical) < 3
            entries.append(
                _SkillEntry(
                    canonical=canonical,
                    is_short=is_short,
                    patterns=lower_forms,
                    case_patterns=all_original,
                )
            )
        return entries

    def _build_long_patterns(self) -> list[tuple[str, re.Pattern]]:
        """Build compiled regex patterns for non-short skills (pure Python, no spaCy).

        Each skill entry gets one combined pattern that alternates across all its
        surface forms (canonical + aliases), longest form first to avoid early
        short-circuit.  Matching is case-insensitive and word-boundary anchored.

        Non-word characters in surface forms (e.g. "c++", "scikit-learn") are
        handled with zero-width assertions instead of \\b because \\b does not
        extend across non-word chars.
        """
        def _form_pattern(form: str) -> str:
            esc = re.escape(form)
            if re.fullmatch(r'\w+', form):
                return r'\b' + esc + r'\b'
            else:
                # form has non-word chars (e.g. "c++", "scikit-learn")
                return r'(?<!\w)' + esc + r'(?!\w)'

        results: list[tuple[str, re.Pattern]] = []
        for entry in self._entries:
            if entry.is_short:
                continue  # handled by _build_short_patterns
            sub_patterns = sorted(
                (_form_pattern(p) for p in entry.patterns),
                key=len,
                reverse=True,
            )
            combined = '|'.join(f'(?:{p})' for p in sub_patterns)
            try:
                results.append(
                    (entry.canonical, re.compile(combined, re.IGNORECASE))
                )
            except re.error as exc:
                logger.warning("Skipping skill %r — bad regex: %s", entry.canonical, exc)
        return results

    def _build_short_patterns(self) -> list[tuple[str, re.Pattern]]:
        """Build compiled regex patterns for short skills (canonical len < 3).

        Strategy — two pattern types depending on the surface form:

        Type A — form contains ONLY word characters (letters/digits):
            • len <= 2: use ``\\b<form>(?![+#\\w])`` with IGNORECASE.
              The negative lookahead ``(?![+#\\w])`` prevents "C" matching
              inside "C++" (→ "+"), "C#" (→ "#"), or a plain word continuation.
            • len > 2 (longer aliases like "golang"): use plain ``\\b<form>\\b``
              with IGNORECASE — no special treatment needed for longer tokens.

        Type B — form contains non-word characters (e.g., "c#"):
            ``\\b`` does not extend across non-word chars, so we use
            ``(?<!\\w)<form>(?!\\w)`` instead.

        All patterns use ``re.IGNORECASE`` so "R", "Go", "C#" etc. match their
        natural capitalisation in real text, while word-boundary rules still
        prevent partial matches.
        """
        def _form_pattern(form: str) -> str:
            """Return a regex fragment for one surface form."""
            esc = re.escape(form)
            if re.fullmatch(r'\w+', form):
                # Pure alpha-numeric form
                if len(form) <= 2:
                    # Short pure-word: block matches inside compound tokens
                    # e.g. C inside C++  (C→+),  C inside C# (C→#)
                    return r'\b' + esc + r'(?![+#\w])'
                return r'\b' + esc + r'\b'
            else:
                # Contains non-word chars (e.g., "c#", "c++"):
                # \b cannot straddle a non-word char, use zero-width assertions.
                return r'(?<!\w)' + esc + r'(?!\w)'

        results: list[tuple[str, re.Pattern]] = []
        for entry in self._entries:
            if not entry.is_short:
                continue
            # Build one sub-pattern per surface form, longest-first so that
            # "r programming" is tried before bare "r" in the alternation.
            sub_patterns = sorted(
                (_form_pattern(f) for f in entry.case_patterns),
                key=len,
                reverse=True,
            )
            combined = '|'.join(f'(?:{p})' for p in sub_patterns)
            results.append(
                (entry.canonical, re.compile(combined, re.IGNORECASE))
            )
        return results



