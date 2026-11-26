"""
app.py — VectorMatch AI: Streamlit Web Interface (Glacier Theme)

Semantic & Skill-Based Alignment Engine for Resumes and Job Descriptions.
Theme: Obsidian & Glacier Ice Blue (from Google Stitch MCP UI Concept)
Run with: streamlit run app.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

# Ensure src/ is on sys.path for direct `streamlit run app.py` execution
_PROJECT_ROOT = Path(__file__).resolve().parent
_SRC_DIR = str(_PROJECT_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import streamlit as st

import config as _cfg
from resume_matcher.errors import EmptyInputError, NoRequirementsError, ParsingError
from resume_matcher.models import MatchResult
from resume_matcher.pipeline import MatchingPipeline

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="VectorMatch AI • Resume & Job Matcher",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# 2. Bespoke Glacier Theme CSS
# -----------------------------------------------------------------------------
GLACIER_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

/* Global variables & obsidian canvas */
:root {
    --bg-canvas: #0A0E1A;
    --bg-surface: #0F1524;
    --bg-card: #111828;
    --bg-card-hover: #141C2E;
    --bg-card-high: #1A2438;
    --primary-glacier: #7DD3FC;
    --primary-glacier-dim: #38BDF8;
    --primary-glow: rgba(125, 211, 252, 0.28);
    --secondary-steel: #88B4CC;
    --accent-violet: #C8A0F0;
    --alert-coral: #FF6B6B;
    --alert-coral-bg: rgba(255, 107, 107, 0.12);
    --success-emerald: #34D399;
    --success-emerald-bg: rgba(52, 211, 153, 0.12);
    --text-primary: #E0E8F0;
    --text-secondary: #A0B4C4;
    --text-dim: #627D98;
    --border-subtle: rgba(74, 96, 112, 0.35);
    --border-glacier: rgba(125, 211, 252, 0.22);
}

/* Base resets & typography */
html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stSidebar"] {
    background-color: #0c111d !important;
    border-right: 1px solid var(--border-subtle) !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.85rem !important;
}

/* Custom Scrollbar */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #0A0E1A;
}
::-webkit-scrollbar-thumb {
    background: #1A2438;
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: #2A3A48;
}

/* Brand Bar & Header */
.glacier-header {
    background: linear-gradient(180deg, rgba(17, 24, 40, 0.85) 0%, rgba(15, 21, 36, 0.6) 100%);
    border: 1px solid var(--border-glacier);
    border-radius: 14px;
    padding: 1.25rem 1.75rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(16px);
    box-shadow: 0 4px 24px -1px rgba(0, 0, 0, 0.35);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}

.brand-title {
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.brand-icon {
    width: 36px;
    height: 36px;
    border-radius: 9px;
    background: #141C2E;
    border: 1px solid var(--primary-glacier);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--primary-glacier);
    box-shadow: 0 0 16px var(--primary-glow);
    font-size: 1.2rem;
}

.brand-subtitle {
    font-size: 0.875rem;
    color: var(--text-secondary);
    font-weight: 400;
    margin-top: 0.15rem;
}

/* Telemetry Badge */
.telemetry-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: rgba(20, 28, 46, 0.7);
    border: 1px solid var(--border-glacier);
    padding: 0.35rem 0.85rem;
    border-radius: 9999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--primary-glacier);
}

.pulsing-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: var(--primary-glacier);
    box-shadow: 0 0 8px var(--primary-glacier);
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(125, 211, 252, 0.7); }
    70% { transform: scale(1.15); box-shadow: 0 0 0 6px rgba(125, 211, 252, 0); }
    100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(125, 211, 252, 0); }
}

/* Glassmorphic Panels */
.glass-panel {
    background: rgba(17, 24, 40, 0.75);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1.25rem;
    backdrop-filter: blur(12px);
    margin-bottom: 1rem;
    box-shadow: inset 0 1px 0 0 rgba(255, 255, 255, 0.05);
}

.glass-panel-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Metric Display Cards */
.glacier-hero-card {
    background: linear-gradient(145deg, rgba(20, 28, 46, 0.9) 0%, rgba(14, 21, 36, 0.95) 100%);
    border: 1px solid var(--border-glacier);
    border-radius: 14px;
    padding: 1.75rem;
    text-align: center;
    backdrop-filter: blur(16px);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4), 0 0 24px -6px var(--primary-glow);
    margin-bottom: 1.5rem;
}

.hero-score-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 3.5rem;
    font-weight: 800;
    color: var(--primary-glacier);
    line-height: 1;
    margin: 0.5rem 0;
    text-shadow: 0 0 25px rgba(125, 211, 252, 0.45);
}

.hero-tier-badge {
    display: inline-block;
    padding: 0.3rem 1.1rem;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.tier-high {
    background: rgba(125, 211, 252, 0.15);
    color: var(--primary-glacier);
    border: 1px solid var(--primary-glacier);
    box-shadow: 0 0 12px var(--primary-glow);
}

.tier-moderate {
    background: rgba(136, 180, 204, 0.15);
    color: var(--secondary-steel);
    border: 1px solid var(--secondary-steel);
}

.tier-low {
    background: var(--alert-coral-bg);
    color: var(--alert-coral);
    border: 1px solid var(--alert-coral);
}

.metric-subgrid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 0.85rem;
    margin-top: 1.25rem;
}

.micro-card {
    background: rgba(17, 24, 40, 0.65);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    text-align: center;
}

.micro-card-label {
    font-size: 0.725rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-weight: 500;
    margin-bottom: 0.25rem;
}

.micro-card-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-primary);
}

/* Skills Chips */
.skill-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.3rem 0.75rem;
    border-radius: 6px;
    font-size: 0.8rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 500;
    margin: 0.25rem;
    transition: all 0.2s ease;
}

.skill-chip-matched {
    background: rgba(52, 211, 153, 0.1);
    color: var(--success-emerald);
    border: 1px solid rgba(52, 211, 153, 0.3);
}

.skill-chip-missing {
    background: var(--alert-coral-bg);
    color: var(--alert-coral);
    border: 1px dashed rgba(255, 107, 107, 0.45);
}

/* Requirement Evidence Card */
.evidence-card {
    background: rgba(17, 24, 40, 0.8);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.85rem;
    transition: border-color 0.2s ease, transform 0.15s ease;
}
.evidence-card:hover {
    border-color: var(--border-glacier);
}

.evidence-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    margin-bottom: 0.65rem;
}

.evidence-req-text {
    font-size: 0.925rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.4;
}

.coverage-tag {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    white-space: nowrap;
}

.coverage-well {
    background: rgba(52, 211, 153, 0.15);
    color: var(--success-emerald);
    border: 1px solid rgba(52, 211, 153, 0.35);
}

.coverage-partly {
    background: rgba(251, 191, 36, 0.15);
    color: #FBBF24;
    border: 1px solid rgba(251, 191, 36, 0.35);
}

.coverage-not {
    background: var(--alert-coral-bg);
    color: var(--alert-coral);
    border: 1px solid rgba(255, 107, 107, 0.35);
}

.evidence-chunk-box {
    background: #0A0E1A;
    border-left: 3px solid var(--primary-glacier);
    padding: 0.65rem 0.85rem;
    border-radius: 0 6px 6px 0;
    margin-top: 0.5rem;
    font-size: 0.825rem;
    color: var(--text-secondary);
    line-height: 1.45;
}

.chunk-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--accent-violet);
    background: rgba(200, 160, 240, 0.12);
    padding: 0.15rem 0.45rem;
    border-radius: 4px;
    margin-right: 0.5rem;
    text-transform: uppercase;
}

/* Primary Button Styling */
div.stButton > button:first-child {
    background: linear-gradient(135deg, #7DD3FC 0%, #38BDF8 100%) !important;
    color: #001F2E !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.65rem 1.5rem !important;
    font-size: 1rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 0 18px var(--primary-glow) !important;
    width: 100% !important;
}

div.stButton > button:first-child:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 0 26px rgba(125, 211, 252, 0.5) !important;
    filter: brightness(1.08) !important;
}

/* Streamlit Inputs & Textarea dark styling */
div[data-baseweb="textarea"] {
    background-color: #0A0E1A !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 8px !important;
}

div[data-baseweb="textarea"]:focus-within {
    border-color: var(--primary-glacier) !important;
    box-shadow: 0 0 0 1px var(--primary-glacier) !important;
}

textarea {
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
}

/* Sliders */
div[data-baseweb="slider"] {
    margin-top: 0.5rem;
}
</style>
"""
st.markdown(GLACIER_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 3. Cached Model & Sample Data Helpers
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_pipeline() -> MatchingPipeline:
    """Instantiate and cache the pipeline (loads embedding model once)."""
    return MatchingPipeline()


def load_sample_pair(sample_key: str) -> tuple[str, str]:
    """Load sample resume and JD text from disk."""
    samples_dir = Path(__file__).parent / "data" / "samples"
    mapping = {
        "Data Science Intern": (
            "resume_01_data_science_student.txt",
            "jd_01_data_science_intern.txt",
        ),
        "Backend Engineer": (
            "resume_02_fullstack_developer.txt",
            "jd_02_backend_engineer.txt",
        ),
        "ML / NLP Engineer": (
            "resume_03_nlp_engineer.txt",
            "jd_03_ml_nlp_engineer.txt",
        ),
    }
    if sample_key in mapping:
        r_file, jd_file = mapping[sample_key]
        r_path = samples_dir / r_file
        jd_path = samples_dir / jd_file
        resume_text = r_path.read_text(encoding="utf-8") if r_path.exists() else ""
        jd_text = jd_path.read_text(encoding="utf-8") if jd_path.exists() else ""
        return resume_text, jd_text
    return "", ""


# -----------------------------------------------------------------------------
# 4. Sidebar: Telemetry & Model Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.5rem;">
            <div class="brand-icon">❄️</div>
            <div>
                <div style="font-weight: 700; font-size: 1.1rem; color: #E0E8F0;">VectorMatch AI</div>
                <div style="font-size: 0.72rem; color: #88B4CC; font-family: 'JetBrains Mono', monospace;">ENGINE WORKBENCH</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="telemetry-chip" style="margin-bottom: 1rem; width: 100%; justify-content: center;">
            <span class="pulsing-dot"></span>
            <span>all-MiniLM-L6-v2 Ready</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### ⚙️ Scoring Parameters")

    # Alpha parameter slider
    alpha = st.slider(
        "Semantic Weight (α)",
        min_value=0.0,
        max_value=1.0,
        value=float(_cfg.ALPHA),
        step=0.05,
        help="Balance between semantic similarity (α) and extracted skill overlap (1 - α).",
    )
    sem_pct = int(round(alpha * 100))
    skill_pct = 100 - sem_pct
    st.markdown(
        f"""
        <div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #88B4CC; font-family: 'JetBrains Mono', monospace; margin-top: -0.5rem; margin-bottom: 0.75rem;">
            <span>Semantic: <b>{sem_pct}%</b></span>
            <span>Skill: <b>{skill_pct}%</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Thresholds
    with st.expander("Coverage Thresholds", expanded=False):
        thresh_well = st.slider(
            "Well Covered Threshold",
            0.40,
            0.90,
            float(_cfg.THRESHOLD_WELL),
            0.05,
            help="Minimum cosine similarity to classify a requirement as Well Covered.",
        )
        thresh_partly = st.slider(
            "Partly Covered Threshold",
            0.20,
            0.70,
            float(_cfg.THRESHOLD_PARTLY),
            0.05,
            help="Minimum cosine similarity to classify a requirement as Partly Covered.",
        )

    # Baseline comparison toggle (Phase 5 ready)
    with_baseline = st.checkbox(
        "Compute TF-IDF Baseline",
        value=False,
        help="Compare dense neural embeddings with a classic keyword TF-IDF baseline.",
    )

    st.markdown("---")
    st.markdown("### 📁 Quick Presets")

    sample_choice = st.selectbox(
        "Load Sample Scenario",
        options=["(Select a preset)", "Data Science Intern", "Backend Engineer", "ML / NLP Engineer"],
        index=0,
        help="Instantly populate candidate resume and target JD with realistic sample data.",
    )

    if st.button("Load Selected Sample", use_container_width=True):
        if sample_choice != "(Select a preset)":
            r_sample, jd_sample = load_sample_pair(sample_choice)
            st.session_state["resume_textarea"] = r_sample
            st.session_state["jd_textarea"] = jd_sample
            st.session_state["sample_banner"] = f"Preset loaded: **{sample_choice}**"
            st.rerun()

    st.markdown("---")
    st.markdown(
        """
        <div style="font-size: 0.75rem; color: #627D98; line-height: 1.5;">
            🔒 <b>Privacy Guard</b><br>
            • 100% offline & local processing<br>
            • Contact info automatically redacted<br>
            • Zero external API or telemetry calls
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# 5. Header Bar
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="glacier-header">
        <div class="brand-title">
            <div class="brand-icon">⚡</div>
            <div>
                <div>AI Resume & Job Matcher</div>
                <div class="brand-subtitle">Semantic & Skill-Based Alignment Engine • Glacier Workbench</div>
            </div>
        </div>
        <div style="display: flex; gap: 0.6rem; align-items: center; flex-wrap: wrap;">
            <span style="background: rgba(200, 160, 240, 0.15); color: #C8A0F0; border: 1px solid rgba(200, 160, 240, 0.3); padding: 0.25rem 0.65rem; border-radius: 6px; font-size: 0.75rem; font-family: 'JetBrains Mono', monospace; font-weight: 600;">v3.4-prod</span>
            <span style="background: rgba(125, 211, 252, 0.12); color: #7DD3FC; border: 1px solid rgba(125, 211, 252, 0.3); padding: 0.25rem 0.65rem; border-radius: 6px; font-size: 0.75rem; font-family: 'JetBrains Mono', monospace; font-weight: 600;">Dense Vectors 384-D</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("sample_banner"):
    st.info(st.session_state["sample_banner"], icon="📁")


# -----------------------------------------------------------------------------
# 6. Dual Input Columns (Resume & JD)
# -----------------------------------------------------------------------------
col_resume, col_jd = st.columns(2, gap="large")

with col_resume:
    st.markdown(
        """
        <div class="glass-panel-title">
            <span>📄</span> Candidate Resume
        </div>
        """,
        unsafe_allow_html=True,
    )
    resume_tab_upload, resume_tab_paste = st.tabs(["📤 Upload File (.pdf, .docx, .txt)", "✏️ Paste Raw Text"])

    resume_file = None
    with resume_tab_upload:
        resume_file = st.file_uploader(
            "Upload resume file",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
            key="resume_uploader",
        )
        if resume_file is not None:
            st.success(f"File loaded: **{resume_file.name}** ({resume_file.size / 1024:.1f} KB)")

    with resume_tab_paste:
        resume_text_input = st.text_area(
            "Paste resume text",
            height=280,
            placeholder="Paste complete resume text here (Summary, Experience, Skills, Education)...",
            label_visibility="collapsed",
            key="resume_textarea",
        )
        if resume_text_input:
            words = len(resume_text_input.split())
            st.caption(f"Estimated Words: {words} • Chars: {len(resume_text_input)}")

with col_jd:
    st.markdown(
        """
        <div class="glass-panel-title">
            <span>🎯</span> Target Job Description
        </div>
        """,
        unsafe_allow_html=True,
    )
    jd_tab_paste, jd_tab_upload = st.tabs(["✏️ Paste Job Description", "📤 Upload JD (.txt)"])

    jd_text_input = ""
    with jd_tab_paste:
        jd_text_input = st.text_area(
            "Paste job description text",
            height=280,
            placeholder="Paste job posting here (About, Responsibilities, Requirements, Preferred skills)...",
            label_visibility="collapsed",
            key="jd_textarea",
        )
        if jd_text_input:
            lines = [l for l in jd_text_input.splitlines() if l.strip()]
            st.caption(f"Estimated Lines: {len(lines)} • Chars: {len(jd_text_input)}")

    with jd_tab_upload:
        jd_file = st.file_uploader(
            "Upload JD file (.txt)",
            type=["txt"],
            label_visibility="collapsed",
            key="jd_uploader",
        )
        if jd_file is not None:
            try:
                jd_text_input = jd_file.read().decode("utf-8")
                st.success(f"JD File loaded: **{jd_file.name}**")
            except Exception as e:
                st.error(f"Failed to read file: {e}")


# -----------------------------------------------------------------------------
# 7. Action Command Bar
# -----------------------------------------------------------------------------
st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
execute_col1, execute_col2, execute_col3 = st.columns([1, 2, 1])

with execute_col2:
    analyze_clicked = st.button("⚡ EXECUTE MATCH ANALYSIS", use_container_width=True)

# -----------------------------------------------------------------------------
# 8. Analysis Engine & Results Display
# -----------------------------------------------------------------------------
if analyze_clicked:
    # Resolve resume input
    resolved_resume: Any = None
    if resume_file is not None:
        resolved_resume = resume_file
    elif resume_text_input and resume_text_input.strip():
        resolved_resume = resume_text_input.strip()

    resolved_jd = jd_text_input.strip() if jd_text_input else ""

    if not resolved_resume:
        st.error("⚠️ Please upload a resume file or paste resume text before analyzing.")
    elif not resolved_jd:
        st.error("⚠️ Please provide a target job description before analyzing.")
    else:
        with st.spinner("Analyzing semantic vectors & extracting skills..."):
            try:
                pipeline = get_pipeline()

                # Override alpha and thresholds dynamically if customized
                pipeline._cfg.ALPHA = alpha
                pipeline._cfg.THRESHOLD_WELL = thresh_well
                pipeline._cfg.THRESHOLD_PARTLY = thresh_partly

                result: MatchResult = pipeline.analyze(
                    resume_input=resolved_resume,
                    jd_text=resolved_jd,
                    with_baseline=with_baseline,
                )

                # Store result in session state
                st.session_state["latest_result"] = result
                st.session_state["latest_alpha"] = alpha

            except ParsingError as e:
                st.error(f"📄 **Parsing Error:** {e}")
            except EmptyInputError as e:
                st.warning(f"📝 **Input Notice:** {e}")
            except NoRequirementsError as e:
                st.warning(f"🎯 **Job Description Notice:** {e}")
            except Exception as e:
                logger.exception("Unexpected error in pipeline execution")
                st.error(f"❌ **Unexpected Error:** {e}")

# Render Results if available in session state
if "latest_result" in st.session_state:
    result: MatchResult = st.session_state["latest_result"]
    used_alpha = st.session_state.get("latest_alpha", alpha)

    st.markdown("---")
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
            <div style="font-size: 1.25rem; font-weight: 700; color: #E0E8F0;">
                📊 Alignment Intelligence Report
            </div>
            <div style="font-size: 0.8rem; color: #88B4CC; font-family: 'JetBrains Mono', monospace;">
                EVALUATION COMPLETE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Hero Score Gauge
    final_pct = round(result.final_score * 100)
    sem_pct = round(result.semantic_score * 100)
    skill_pct = round(result.skill_score * 100) if result.skill_score is not None else None

    if final_pct >= 75:
        tier_class = "tier-high"
        tier_label = "Strong Match"
    elif final_pct >= 50:
        tier_class = "tier-moderate"
        tier_label = "Moderate Match"
    else:
        tier_class = "tier-low"
        tier_label = "Deficit / Low Match"

    skill_display = f"{skill_pct}%" if skill_pct is not None else "N/A"
    baseline_display = f"{round(result.baseline_score * 100)}%" if result.baseline_score is not None else "—"

    st.markdown(
        f"""
        <div class="glacier-hero-card">
            <div class="hero-tier-badge {tier_class}">{tier_label}</div>
            <div class="hero-score-number">{final_pct}%</div>
            <div style="font-size: 0.9rem; color: #A0B4C4; font-weight: 500;">
                Overall Candidate-to-Job Fit
            </div>
            <div class="metric-subgrid">
                <div class="micro-card">
                    <div class="micro-card-label">Semantic Similarity</div>
                    <div class="micro-card-value" style="color: #7DD3FC;">{sem_pct}%</div>
                </div>
                <div class="micro-card">
                    <div class="micro-card-label">Skill Overlap</div>
                    <div class="micro-card-value" style="color: #34D399;">{skill_display}</div>
                </div>
                <div class="micro-card">
                    <div class="micro-card-label">Blend Weights</div>
                    <div class="micro-card-value" style="color: #C8A0F0; font-size: 1.05rem; padding-top: 0.2rem;">
                        {int(round(result.alpha_used * 100))}% / {100 - int(round(result.alpha_used * 100))}%
                    </div>
                </div>
                <div class="micro-card">
                    <div class="micro-card-label">Baseline (TF-IDF)</div>
                    <div class="micro-card-value" style="color: #88B4CC;">{baseline_display}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Skill Deficit & Overlap Analysis
    st.markdown("### 🧬 Skill Matrix & Deficit Analysis")
    skills_col1, skills_col2 = st.columns(2)

    with skills_col1:
        matched = result.matched_skills
        st.markdown(
            f"""
            <div class="glass-panel">
                <div class="glass-panel-title" style="color: #34D399;">
                    <span>✓</span> Matched Skills ({len(matched)})
                </div>
                <div>
            """,
            unsafe_allow_html=True,
        )
        if matched:
            chips_html = "".join(
                [f'<span class="skill-chip skill-chip-matched">✓ {s}</span>' for s in matched]
            )
            st.markdown(f"<div>{chips_html}</div></div>", unsafe_allow_html=True)
        else:
            st.markdown(
                "<div style='color: #627D98; font-size: 0.85rem;'>No direct skill matches detected in catalog.</div></div>",
                unsafe_allow_html=True,
            )

    with skills_col2:
        missing = result.missing_skills
        st.markdown(
            f"""
            <div class="glass-panel">
                <div class="glass-panel-title" style="color: #FF6B6B;">
                    <span>!</span> Missing / Required Skills ({len(missing)})
                </div>
                <div>
            """,
            unsafe_allow_html=True,
        )
        if missing:
            chips_html = "".join(
                [f'<span class="skill-chip skill-chip-missing">✕ {s}</span>' for s in missing]
            )
            st.markdown(f"<div>{chips_html}</div></div>", unsafe_allow_html=True)
        else:
            st.markdown(
                "<div style='color: #34D399; font-size: 0.85rem;'>All identified JD skills are covered!</div></div>",
                unsafe_allow_html=True,
            )

    # 3. Per-Requirement Evidence & Justification
    st.markdown("### 🔍 Per-Requirement Evidence & Justification")

    # Filter tabs
    total_reqs = len(result.evidence)
    well_count = sum(1 for e in result.evidence if e.label == "well covered")
    partly_count = sum(1 for e in result.evidence if e.label == "partly covered")
    not_count = sum(1 for e in result.evidence if e.label == "not covered")

    filter_choice = st.radio(
        "Filter by coverage status:",
        [
            f"All ({total_reqs})",
            f"Well Covered ({well_count})",
            f"Partly Covered ({partly_count})",
            f"Not Covered ({not_count})",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    filter_map = {
        f"Well Covered ({well_count})": "well covered",
        f"Partly Covered ({partly_count})": "partly covered",
        f"Not Covered ({not_count})": "not covered",
    }

    selected_filter = filter_map.get(filter_choice, "all")

    for idx, ev in enumerate(result.evidence, 1):
        if selected_filter != "all" and ev.label != selected_filter:
            continue

        if ev.label == "well covered":
            tag_class = "coverage-well"
            tag_text = f"Well Covered • {round(ev.similarity * 100)}%"
        elif ev.label == "partly covered":
            tag_class = "coverage-partly"
            tag_text = f"Partly Covered • {round(ev.similarity * 100)}%"
        else:
            tag_class = "coverage-not"
            tag_text = f"Not Covered • {round(ev.similarity * 100)}%"

        chunk_text = ev.best_chunk.text if ev.best_chunk else "No matching resume section found."
        chunk_sec = ev.best_chunk.section if ev.best_chunk else "none"

        st.markdown(
            f"""
            <div class="evidence-card">
                <div class="evidence-header">
                    <div>
                        <span style="color: #88B4CC; font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; margin-right: 0.4rem;">#{idx}</span>
                        <span class="evidence-req-text">{ev.requirement.text}</span>
                        <div style="margin-top: 0.25rem;">
                            <span style="font-size: 0.7rem; color: #627D98; font-family: 'JetBrains Mono', monospace;">
                                Category: {ev.requirement.section_type} • Weight: {ev.requirement.weight}
                            </span>
                        </div>
                    </div>
                    <span class="coverage-tag {tag_class}">{tag_text}</span>
                </div>
                <div class="evidence-chunk-box">
                    <span class="chunk-badge">{chunk_sec}</span>
                    <span>{chunk_text}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 4. Export & Download Actions
    st.markdown("### 💾 Export Analysis")
    export_col1, export_col2 = st.columns(2)

    with export_col1:
        # JSON export
        export_dict = {
            "final_score": result.final_score,
            "semantic_score": result.semantic_score,
            "skill_score": result.skill_score,
            "alpha_used": result.alpha_used,
            "matched_skills": result.matched_skills,
            "missing_skills": result.missing_skills,
            "evidence": [
                {
                    "requirement": e.requirement.text,
                    "section_type": e.requirement.section_type,
                    "weight": e.requirement.weight,
                    "similarity": round(e.similarity, 4),
                    "label": e.label,
                    "best_chunk": {
                        "section": e.best_chunk.section,
                        "text": e.best_chunk.text,
                    } if e.best_chunk else None,
                }
                for e in result.evidence
            ],
        }
        json_str = json.dumps(export_dict, indent=2)
        st.download_button(
            label="📥 Download JSON Report",
            data=json_str,
            file_name="vectormatch_report.json",
            mime="application/json",
            use_container_width=True,
        )

    with export_col2:
        # Markdown summary export
        md_lines = [
            f"# VectorMatch AI Analysis Report",
            f"",
            f"- **Overall Match Score:** {final_pct}% ({tier_label})",
            f"- **Semantic Similarity:** {sem_pct}%",
            f"- **Skill Overlap Score:** {skill_display}",
            f"- **Weight Formula:** {int(round(result.alpha_used * 100))}% Semantic / {100 - int(round(result.alpha_used * 100))}% Skill",
            f"",
            f"## Matched Skills ({len(result.matched_skills)})",
            ", ".join(result.matched_skills) if result.matched_skills else "None",
            f"",
            f"## Missing Skills ({len(result.missing_skills)})",
            ", ".join(result.missing_skills) if result.missing_skills else "None",
            f"",
            f"## Requirement Evidence",
        ]
        for i, e in enumerate(result.evidence, 1):
            md_lines.append(
                f"{i}. **[{e.label.upper()} - {round(e.similarity * 100)}%]** {e.requirement.text}"
            )
            if e.best_chunk:
                md_lines.append(f"   > *[{e.best_chunk.section}]* {e.best_chunk.text}")
            md_lines.append("")

        md_str = "\n".join(md_lines)
        st.download_button(
            label="📄 Download Markdown Report",
            data=md_str,
            file_name="vectormatch_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
