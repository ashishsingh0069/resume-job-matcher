"""
config.py
---------
All configurable defaults for the resume-matcher pipeline.

Every value here is a *configurable default*, not a fixed truth.
Tune these on validation data without touching any logic file.

See PRD Section 7.4 for the full description of each parameter.
"""

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------

#: Primary model.  Small and CPU-friendly.
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

#: Alternative model that can be swapped in for evaluation.
#: EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# ---------------------------------------------------------------------------
# Scoring weights and thresholds
# ---------------------------------------------------------------------------

#: Weight of the semantic score in the final blended score.
#: final_score = ALPHA * semantic_score + (1 - ALPHA) * skill_score
#: Lowered from 0.6 to 0.5 to give equal weight to skill matching,
#: which significantly improves accuracy when skills.json is comprehensive.
ALPHA: float = 0.5

#: Coverage-label thresholds (inclusive lower bound).
#: similarity >= THRESHOLD_WELL              -> "well covered"
#: THRESHOLD_PARTLY <= similarity < THRESHOLD_WELL -> "partly covered"
#: similarity < THRESHOLD_PARTLY            -> "not covered"
#: Lowered from 0.60/0.40 to 0.50/0.30 because all-MiniLM-L6-v2 produces
#: real-world cosine similarities in the 0.35–0.55 range for genuinely
#: relevant resume↔JD pairs.  The old thresholds marked almost everything
#: as "not covered", hiding real alignment.
THRESHOLD_WELL: float = 0.50
THRESHOLD_PARTLY: float = 0.30

#: Per-section-type requirement weights used in the JD parser.
REQUIREMENT_WEIGHTS: dict[str, float] = {
    "requirements": 1.0,
    "responsibilities": 0.8,
    "preferred": 0.5,
    "other": 0.5,
    "boilerplate": 0.1,
}

# ---------------------------------------------------------------------------
# Chunking limits
# ---------------------------------------------------------------------------

#: Chunks shorter than this many words are discarded.
MIN_CHUNK_WORDS: int = 3

#: JD requirement bullets shorter than this many words are discarded.
#: Deliberately lower than MIN_CHUNK_WORDS because short bullets like
#: "Python proficiency." (2 words) are legitimate requirements.
MIN_REQUIREMENT_WORDS: int = 2

#: Chunks longer than this many words are split at sentence / comma boundaries.
MAX_CHUNK_WORDS: int = 60

# ---------------------------------------------------------------------------
# Parsing limits
# ---------------------------------------------------------------------------

#: If a PDF yields fewer characters than this across all pages, raise
#: ParsingError (likely a scanned image with no text layer).
MIN_PDF_CHARS: int = 50

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------

#: Path to the skill dictionary (relative to the project root).
SKILLS_PATH: str = "data/skills.json"

# ---------------------------------------------------------------------------
# Resume section headings
# ---------------------------------------------------------------------------
# Each key is the canonical section name; values are the trigger phrases
# recognised case-insensitively.  Extend this dict (not the code) to add
# more heading variants.

RESUME_HEADINGS: dict[str, list[str]] = {
    "skills": [
        "skills",
        "technical skills",
        "core competencies",
    ],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "internship",
        "internships",
    ],
    "projects": [
        "projects",
        "academic projects",
        "personal projects",
    ],
    "education": [
        "education",
        "academic background",
        "qualifications",
    ],
    "certifications": [
        "certifications",
        "certificates",
        "courses",
    ],
    "summary": [
        "summary",
        "objective",
        "profile",
        "about me",
    ],
}

# ---------------------------------------------------------------------------
# Job-description section headings
# ---------------------------------------------------------------------------
# Maps trigger phrases to their canonical section_type.

JD_HEADINGS: dict[str, str] = {
    # requirements
    "requirements": "requirements",
    "qualifications": "requirements",
    "what we are looking for": "requirements",
    "must have": "requirements",
    "you have": "requirements",
    "skills required": "requirements",
    # responsibilities
    "responsibilities": "responsibilities",
    "what you will do": "responsibilities",
    "what you'll do": "responsibilities",
    "role": "responsibilities",
    "duties": "responsibilities",
    # preferred
    "preferred": "preferred",
    "nice to have": "preferred",
    "bonus": "preferred",
    "good to have": "preferred",
    # boilerplate
    "about us": "boilerplate",
    "about the company": "boilerplate",
    "about the role": "boilerplate",
    "about this role": "boilerplate",
    "who we are": "boilerplate",
    "overview": "boilerplate",
    "benefits": "boilerplate",
    "perks": "boilerplate",
    "we offer": "boilerplate",
    "equal opportunity": "boilerplate",
    "how to apply": "boilerplate",
    "compensation": "boilerplate",
    "salary": "boilerplate",
}
