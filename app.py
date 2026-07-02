"""
app.py
======
VoiceVerse AI — Streamlit front-end.

This file is intentionally thin: it only handles UI rendering, file
uploads/downloads, and session state. All real processing logic lives in
`modules/pipeline.py` and the individual stage modules, which know
nothing about Streamlit. That separation keeps the pipeline reusable and
testable outside of a browser context.

Run with:
    streamlit run app.py
"""

import importlib.util
import traceback
from pathlib import Path

import streamlit as st

from config import Config
from utils.helpers import language_name_from_code, safe_filename, timestamp
from utils.logger import get_logger

logger = get_logger(__name__)

# ----------------------------------------------------------------------
# Page configuration — must be the very first Streamlit call.
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="VoiceVerse AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------
# Dependency check — fail fast with a friendly message instead of a
# raw stack trace if `pip install -r requirements.txt` wasn't run.
# ----------------------------------------------------------------------
_REQUIRED_MODULES = {
    "faster_whisper": "faster-whisper",
    "deep_translator": "deep-translator",
    "moviepy": "moviepy",
    "TTS": "coqui-tts",
    "torch": "torch",
    "resemblyzer": "resemblyzer",
    "speechbrain": "speechbrain",
}


def _check_dependencies() -> list:
    """Return the list of missing required pip packages, if any."""
    missing = []
    for module_name, package_name in _REQUIRED_MODULES.items():
        if importlib.util.find_spec(module_name) is None:
            missing.append(package_name)
    return missing


# ----------------------------------------------------------------------
# Design system — colors / type / a small "signature" equalizer motif.
# Palette: deep indigo surface, amber "voice energy" accent, sky-blue
# "language" accent. Avoids generic AI-app defaults on purpose.
# ----------------------------------------------------------------------
_CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --vv-bg-deep: #1E1B4B;
    --vv-bg-surface: #2D2A6E;
    --vv-amber: #F59E0B;
    --vv-sky: #38BDF8;
    --vv-text: #F8FAFC;
    --vv-text-muted: #C7D2FE;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.vv-hero {
    background: linear-gradient(135deg, var(--vv-bg-deep) 0%, var(--vv-bg-surface) 100%);
    border-radius: 18px;
    padding: 2rem 2.25rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
}

.vv-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 2.1rem;
    color: var(--vv-text);
    margin: 0;
    letter-spacing: -0.01em;
}

.vv-hero-title span { color: var(--vv-amber); }

.vv-hero-subtitle {
    font-family: 'Inter', sans-serif;
    color: var(--vv-text-muted);
    font-size: 0.95rem;
    margin-top: 0.35rem;
}

/* Signature element: a small animated "waveform" — the one bold visual
   flourish on the page, kept deliberately restrained elsewhere. */
.vv-eq { display: flex; align-items: flex-end; gap: 4px; height: 36px; }
.vv-eq span {
    width: 5px;
    border-radius: 3px;
    background: linear-gradient(180deg, var(--vv-amber) 0%, var(--vv-sky) 100%);
    animation: vv-eq-bounce 1.1s ease-in-out infinite;
}
.vv-eq span:nth-child(1) { height: 14px; animation-delay: 0s; }
.vv-eq span:nth-child(2) { height: 28px; animation-delay: 0.15s; }
.vv-eq span:nth-child(3) { height: 36px; animation-delay: 0.3s; }
.vv-eq span:nth-child(4) { height: 22px; animation-delay: 0.45s; }
.vv-eq span:nth-child(5) { height: 30px; animation-delay: 0.6s; }

@keyframes vv-eq-bounce {
    0%, 100% { transform: scaleY(0.45); }
    50% { transform: scaleY(1); }
}
@media (prefers-reduced-motion: reduce) {
    .vv-eq span { animation: none; }
}

.vv-card {
    background: var(--vv-bg-surface);
    border-left: 4px solid var(--vv-amber);
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
}
.vv-card.vv-card-sky { border-left-color: var(--vv-sky); }
.vv-card-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: var(--vv-text-muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.vv-card-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.6rem;
    color: var(--vv-text);
    font-weight: 600;
}
.vv-card-caption {
    font-size: 0.8rem;
    color: var(--vv-text-muted);
    margin-top: 0.25rem;
}

.stButton > button[kind="primary"] {
    background: var(--vv-amber);
    border: none;
    font-weight: 600;
}
</style>
"""

st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def render_hero() -> None:
    """Render the header banner: logo placeholder, title, signature equalizer."""
    st.markdown(
        """
        <div class="vv-hero">
            <div>
                <p class="vv-hero-title">🎙️ Voice<span>Verse</span> AI</p>
                <p class="vv-hero-subtitle">
                    Multilingual video translation with speaker-identity-preserving voice cloning
                </p>
            </div>
            <div class="vv-eq"><span></span><span></span><span></span><span></span><span></span></div>
        </div>
        """,
        unsafe_allow_html=True,
        # NOTE: the emoji microphone above is a placeholder logo.
        # Replace with `st.image("assets/logo.png")` once branded artwork exists.
    )


def render_metric_card(label: str, value: str, caption: str = "", accent: str = "amber") -> None:
    """Render one of the small KPI-style cards used for results (similarity, emotion, etc.)."""
    accent_class = "vv-card-sky" if accent == "sky" else ""
    st.markdown(
        f"""
        <div class="vv-card {accent_class}">
            <div class="vv-card-label">{label}</div>
            <div class="vv-card-value">{value}</div>
            <div class="vv-card-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize all Streamlit session-state keys used by this app."""
    defaults = {
        "video_path": None,
        "uploaded_filename": None,
        "results": None,
        "pipeline_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def save_uploaded_video(uploaded_file) -> Path:
    """Persist an uploaded Streamlit file object to the input/ directory."""
    filename = f"{timestamp()}_{safe_filename(uploaded_file.name)}"
    save_path = Config.INPUT_DIR / filename
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    logger.info(f"Uploaded video saved to: {save_path}")
    return save_path


def run_pipeline_with_progress(video_path: Path, target_lang_name: str):
    """Run the translation pipeline while reporting progress to the UI."""
    target_lang_code = Config.SUPPORTED_LANGUAGES[target_lang_name]

    progress_bar = st.progress(0)
    status_placeholder = st.empty()

    def on_progress(stage: str, percent: int) -> None:
        progress_bar.progress(min(percent, 100))
        status_placeholder.info(f"⏳ {stage}...")

    pipeline = get_pipeline()
    result = pipeline.run(video_path, target_lang_code, progress_callback=on_progress)
    status_placeholder.success("✅ Translation complete!")
    return result


@st.cache_resource(show_spinner=False)
def get_pipeline():
    """Build (and cache across reruns) the heavy processing pipeline."""
    from modules.pipeline import VideoTranslationPipeline

    return VideoTranslationPipeline()


def render_sidebar() -> None:
    """Render sidebar with app info and current configuration."""
    with st.sidebar:
        st.markdown("### ℹ️ About VoiceVerse AI")
        st.write(
            "Upload a video, pick a target language, and VoiceVerse AI will "
            "transcribe, translate, and re-voice it in a cloned version of "
            "the original speaker's voice."
        )
        st.markdown("---")
        st.markdown("### ⚙️ Current Settings")
        st.caption(f"Speech-to-text model: `faster-whisper ({Config.WHISPER_MODEL_SIZE})`")
        st.caption(f"Voice cloning model: `XTTS-v2`")
        st.caption(f"Device: `CPU`")
        st.markdown("---")
        st.markdown(
            "**Research pipeline** — Resemblyzer cosine-similarity speaker "
            "verification and SpeechBrain emotion detection run after each "
            "translation. See the README for the AdamW optimization roadmap."
        )


def main() -> None:
    """Application entry point."""
    init_session_state()
    render_sidebar()
    render_hero()

    missing_deps = _check_dependencies()
    if missing_deps:
        st.error(
            "Missing required dependencies: **" + ", ".join(missing_deps) + "**.\n\n"
            "Please run `pip install -r requirements.txt` and restart the app."
        )
        st.stop()

    # ------------------------------------------------------------------
    # Upload + preview
    # ------------------------------------------------------------------
    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.subheader("1. Upload your video")
        uploaded_file = st.file_uploader(
            "Drag and drop or browse for a video file",
            type=[ext.lstrip(".") for ext in Config.ALLOWED_VIDEO_EXTENSIONS],
            help=f"Max recommended size: {Config.MAX_UPLOAD_SIZE_MB} MB",
        )

        if uploaded_file is not None:
            if st.session_state.uploaded_filename != uploaded_file.name:
                st.session_state.video_path = save_uploaded_video(uploaded_file)
                st.session_state.uploaded_filename = uploaded_file.name
                st.session_state.results = None  # reset stale results on new upload
                st.session_state.pipeline_error = None

        if st.session_state.video_path is not None:
            st.video(str(st.session_state.video_path))

    with right_col:
        st.subheader("2. Choose target language")
        target_lang_name = st.selectbox(
            "Translate into:",
            options=list(Config.SUPPORTED_LANGUAGES.keys()),
            index=0,
        )

        st.subheader("3. Translate")
        translate_clicked = st.button(
            "🚀 Translate Video",
            type="primary",
            disabled=st.session_state.video_path is None,
            use_container_width=True,
        )

        if st.session_state.video_path is None:
            st.caption("Upload a video on the left to enable translation.")

        if translate_clicked and st.session_state.video_path is not None:
            st.session_state.pipeline_error = None
            try:
                result = run_pipeline_with_progress(st.session_state.video_path, target_lang_name)
                st.session_state.results = result
            except Exception as exc:  # noqa: BLE001 — surface any failure to the user
                logger.exception("Pipeline execution failed.")
                st.session_state.pipeline_error = str(exc)
                st.session_state.results = None

    if st.session_state.pipeline_error:
        st.error(f"❌ Processing failed: {st.session_state.pipeline_error}")
        with st.expander("Show technical details"):
            st.code(traceback.format_exc())

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    result = st.session_state.results
    if result is not None:
        st.markdown("---")
        st.subheader("📋 Results")

        c1, c2 = st.columns(2)
        with c1:
            render_metric_card(
                "Detected Language",
                language_name_from_code(result.detected_language),
                "Automatically detected by Faster-Whisper",
            )
        with c2:
            render_metric_card("Target Language", target_lang_name, "Selected by you", accent="sky")

        st.markdown("#### 📜 Transcripts")
        t1, t2 = st.columns(2)
        with t1:
            st.text_area("Original transcript", result.transcript, height=220)
        with t2:
            st.text_area("Translated transcript", result.translated_text, height=220)

        st.markdown("#### 📊 Speaker & Emotion Analysis")
        a1, a2 = st.columns(2)
        with a1:
            render_metric_card(
                "Speaker Similarity",
                f"{result.speaker_similarity * 100:.1f}%",
                "Cosine similarity (Resemblyzer) between original and cloned speaker embeddings.",
            )
        with a2:
            render_metric_card(
                "Detected Emotion",
                result.emotion_label,
                f"{result.emotion_confidence * 100:.1f}% confidence — "
                "SpeechBrain IEMOCAP classifier on original audio.",
                accent="sky",
            )

        st.markdown("#### 🎬 Translated Video Preview")
        st.video(str(result.translated_video_path))

        st.markdown("#### ⬇️ Downloads")
        d1, d2 = st.columns(2)
        with d1:
            with open(result.translated_audio_path, "rb") as f:
                st.download_button(
                    "Download Translated Audio (.wav)",
                    f.read(),
                    file_name=Config.TRANSLATED_AUDIO_FILENAME,
                    mime="audio/wav",
                    use_container_width=True,
                )
        with d2:
            with open(result.translated_video_path, "rb") as f:
                st.download_button(
                    "Download Translated Video (.mp4)",
                    f.read(),
                    file_name=Config.TRANSLATED_VIDEO_FILENAME,
                    mime="video/mp4",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
