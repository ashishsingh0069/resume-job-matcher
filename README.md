# AI-Powered Resume & Job Matching System

> **Project:** Minor Project – AIML/AIDS 451, Delhi Technical Campus, Greater Noida  
> **Author:** Ashish Singh  
> **Status:** Phase 0 scaffold complete — build continues through Phase 7.

---

## What this is

A **local, offline-capable** web application where a job-seeker uploads one resume and
pastes one job description and receives:

- A **match score** (%) combining semantic similarity and skill overlap.
- A list of **matched** and **missing** skills.
- **Per-requirement evidence**: which resume line best supports each job requirement and
  whether it is _well covered_, _partly covered_, or _not covered_.
- A **keyword (TF-IDF) baseline** score for comparison.

All processing happens on your own machine.  No resume text is ever sent to any server.
The embedding model is downloaded once from Hugging Face and then works completely offline.

---

## Quick start (full docs in Phase 7)

```bash
# 1. Clone or download the project
cd resume-job-matcher

# 2. Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the web app
streamlit run app.py
```

---

## Running the tests

```bash
pytest tests/
```

Phase 0 tests cover: package imports, all dataclasses, custom exceptions, config keys,
`data/skills.json` schema, and sample file presence.  No ML model download is required
to run these tests.

---

## Project structure

```
resume-job-matcher/
├── README.md
├── requirements.txt
├── config.py                    # All tunable defaults — edit here, not in logic files
├── app.py                       # Streamlit entry point
├── data/
│   ├── skills.json              # ~100-skill dictionary — extend by editing this file
│   └── samples/                 # Synthetic resumes and job descriptions (no real data)
├── src/resume_matcher/
│   ├── __init__.py
│   ├── models.py                # Dataclasses (Chunk, ResumeDocument, MatchResult …)
│   ├── errors.py                # ParsingError, EmptyInputError, NoRequirementsError
│   ├── parser.py                # DocumentParser  [Phase 1]
│   ├── preprocess.py            # TextPreprocessor  [Phase 1]
│   ├── embedding.py             # EmbeddingModel  [Phase 2]
│   ├── scoring.py               # SimilarityScorer  [Phase 2]
│   ├── skills.py                # SkillExtractor  [Phase 3]
│   ├── explain.py               # Explainer  [Phase 2]
│   ├── baseline.py              # KeywordBaseline  [Phase 5]
│   ├── pipeline.py              # MatchingPipeline  [Phase 2]
│   ├── cli.py                   # Command-line entry  [Phase 2]
│   ├── classifier.py            # FitClassifier (optional, Phase 6)
│   └── storage.py               # SQLite storage (optional, Phase 6)
├── scripts/
│   ├── evaluate_baseline.py     # [Phase 5]
│   └── fairness_check.py        # [Phase 5]
└── tests/
    ├── fixtures/                # Static test files
    └── test_*.py
```

---

## Extending the skill dictionary

Open `data/skills.json` and add an entry:

```json
"dbt": { "category": "tools", "aliases": ["data build tool"] }
```

No code change is needed.

---

## Configuration

All tunable parameters live in `config.py`:

| Parameter | Default | Meaning |
|---|---|---|
| `ALPHA` | `0.6` | Weight of semantic score vs skill score |
| `THRESHOLD_WELL` | `0.60` | Minimum similarity for "well covered" |
| `THRESHOLD_PARTLY` | `0.40` | Minimum similarity for "partly covered" |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence-transformer model to use |
| `MIN_CHUNK_WORDS` | `3` | Discard resume chunks shorter than this |
| `MAX_CHUNK_WORDS` | `60` | Split chunks longer than this |

---

## Known limitations

- The system compares text and cannot verify whether claims in a resume are true.
- Scanned (image-only) resumes are not supported.
- A general pre-trained model handles highly specialised vocabulary less well than everyday language.
- Section and requirement detection use simple heading rules and may fail on unusual layouts;
  the pipeline falls back to sentence-level processing.
- The skill dictionary covers only the skills listed in it.
- Any fit labels used by the optional classifier are synthetic and do not represent real hiring decisions.
- Scores are advice for the job-seeker and are **not** a hiring decision.

---

## Privacy

- All analysis is performed locally on your machine.
- Contact information (e-mail, phone, URLs) is removed from resume text before any scoring or display.
- Resume text is never written to disk (unless you explicitly enable the optional local storage toggle in the UI).
- No API keys, cloud credentials, or `.env` files are used.

---

## Phases

| Phase | Content | Status |
|---|---|---|
| 0 | Scaffold, models, config, errors, skills.json, samples | ✅ Complete |
| 1 | DocumentParser, TextPreprocessor, tests T1–T3, T9 | 🔲 |
| 2 | EmbeddingModel, SimilarityScorer, Explainer, Pipeline, CLI | 🔲 |
| 3 | SkillExtractor, combined final score, coverage labels | 🔲 |
| 4 | Full Streamlit web interface (Section 6 of PRD) | 🔲 |
| 5 | KeywordBaseline, evaluate_baseline.py, fairness_check.py | 🔲 |
| 6 | Optional: SQLite storage, logistic-regression classifier | 🔲 |
| 7 | Full README, documentation | 🔲 |
