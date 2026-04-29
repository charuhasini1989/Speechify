import streamlit as st
import numpy as np
import librosa
import soundfile as sf
import tempfile
import os
from audio_recorder_streamlit import audio_recorder
from utils.transcriber import transcribe_audio
from utils.aligner import align_texts, compute_word_scores
from utils.features import extract_features
from utils.visualizer import plot_waveform, plot_pitch, plot_scores

st.set_page_config(
    page_title="Speechify",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Styles ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f1a; }
    .stApp { background-color: #0f0f1a; color: #e0e0e0; }
    .metric-card {
        background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #3a3a5e;
        margin: 6px 0;
    }
    .metric-value { font-size: 2.4rem; font-weight: 700; }
    .metric-label { font-size: 0.85rem; color: #aaa; margin-top: 4px; }
    .word-chip {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        margin: 3px;
        font-size: 0.9rem;
        font-weight: 600;
    }
    .good  { background:#1a3a2a; color:#4caf50; border:1px solid #4caf50; }
    .ok    { background:#3a3a1a; color:#ffeb3b; border:1px solid #ffeb3b; }
    .poor  { background:#3a1a1a; color:#f44336; border:1px solid #f44336; }
    .section-header {
        font-size: 1.2rem; font-weight: 700;
        color: #7c83fd; margin: 18px 0 8px 0;
        border-bottom: 1px solid #2a2a4e; padding-bottom: 6px;
    }
    .tip-box {
        background: #1a2a3a; border-left: 3px solid #7c83fd;
        border-radius: 6px; padding: 12px 16px; margin: 8px 0;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/microphone.png", width=60)
    st.title("Speechify")
    st.caption("Pronunciation Coach powered by AI")
    st.divider()

    st.markdown("### ⚙️ Settings")
    model_size = st.selectbox("Whisper Model", ["tiny", "base", "small"], index=1,
                               help="Larger = more accurate but slower")
    show_pitch  = st.toggle("Show pitch analysis", value=True)
    show_wave   = st.toggle("Show waveforms", value=True)
    st.divider()

    st.markdown("### 📖 How it works")
    st.markdown("""
1. Upload or record a **reference** audio
2. Record **your** speech
3. Get word-level feedback instantly
    """)
    st.divider()
    st.caption("Built with Whisper · librosa · DTW · Streamlit")

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("<h1 style='text-align:center;color:#7c83fd;'>🎙️ Speechify</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#aaa;'>Compare your pronunciation against a reference. Get word-level feedback.</p>", unsafe_allow_html=True)
st.divider()

# ── Step 1: Reference Audio ───────────────────────────────────────────────────
st.markdown("<div class='section-header'>Step 1 — Reference Audio</div>", unsafe_allow_html=True)
ref_col1, ref_col2 = st.columns([1, 1])

with ref_col1:
    ref_option = st.radio("Source", ["Upload a file", "Record now"], horizontal=True)

ref_audio_path = None

with ref_col2:
    if ref_option == "Upload a file":
        ref_file = st.file_uploader("Upload reference audio", type=["wav", "mp3", "m4a", "ogg"], label_visibility="collapsed")
        if ref_file:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            audio_data, sr = librosa.load(ref_file, sr=16000)
            sf.write(tmp.name, audio_data, sr)
            ref_audio_path = tmp.name
            st.audio(ref_file)
    else:
        st.markdown("**Record reference:**")
        ref_bytes = audio_recorder(key="ref_recorder", pause_threshold=3.0, icon_size="2x")
        if ref_bytes:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            tmp.write(ref_bytes)
            tmp.flush()
            ref_audio_path = tmp.name
            st.audio(ref_bytes, format="audio/wav")
            st.success("Reference recorded!")

# ── Step 2: Your Audio ────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>Step 2 — Your Speech</div>", unsafe_allow_html=True)
usr_col1, usr_col2 = st.columns([1, 1])

user_audio_path = None

with usr_col1:
    usr_option = st.radio("Source ", ["Record now", "Upload a file"], horizontal=True)

with usr_col2:
    if usr_option == "Upload a file":
        usr_file = st.file_uploader("Upload your audio", type=["wav", "mp3", "m4a", "ogg"], label_visibility="collapsed")
        if usr_file:
            tmp2 = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            audio_data2, sr2 = librosa.load(usr_file, sr=16000)
            sf.write(tmp2.name, audio_data2, sr2)
            user_audio_path = tmp2.name
            st.audio(usr_file)
    else:
        st.markdown("**Record yourself:**")
        usr_bytes = audio_recorder(key="usr_recorder", pause_threshold=3.0, icon_size="2x")
        if usr_bytes:
            tmp2 = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
            tmp2.write(usr_bytes)
            tmp2.flush()
            user_audio_path = tmp2.name
            st.audio(usr_bytes, format="audio/wav")
            st.success("Your audio recorded!")

# ── Step 3: Analyse ───────────────────────────────────────────────────────────
st.divider()
analyse_btn = st.button("🔍 Analyse Pronunciation", use_container_width=True, type="primary",
                         disabled=(ref_audio_path is None or user_audio_path is None))

if not ref_audio_path or not user_audio_path:
    st.info("⬆️  Complete both steps above to enable analysis.")

if analyse_btn and ref_audio_path and user_audio_path:
    with st.spinner("Transcribing reference audio..."):
        ref_transcript = transcribe_audio(ref_audio_path, model_size)

    with st.spinner("Transcribing your audio..."):
        usr_transcript = transcribe_audio(user_audio_path, model_size)

    with st.spinner("Aligning and scoring..."):
        alignment     = align_texts(ref_transcript, usr_transcript)
        word_scores   = compute_word_scores(alignment)
        ref_features  = extract_features(ref_audio_path)
        usr_features  = extract_features(user_audio_path)

    # ── Overall Scores ────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>📊 Overall Results</div>", unsafe_allow_html=True)

    accuracy   = word_scores["overall_accuracy"]
    fluency    = usr_features["fluency_score"]
    rhythm_sim = usr_features["rhythm_similarity"]

    c1, c2, c3 = st.columns(3)
    def score_color(v):
        if v >= 75: return "#4caf50"
        if v >= 50: return "#ffeb3b"
        return "#f44336"

    with c1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value' style='color:{score_color(accuracy)}'>{accuracy:.0f}%</div>
            <div class='metric-label'>Pronunciation Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value' style='color:{score_color(fluency)}'>{fluency:.0f}%</div>
            <div class='metric-label'>Fluency Score</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-value' style='color:{score_color(rhythm_sim)}'>{rhythm_sim:.0f}%</div>
            <div class='metric-label'>Rhythm Similarity</div>
        </div>""", unsafe_allow_html=True)

    # ── Transcripts ───────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>📝 Transcripts</div>", unsafe_allow_html=True)
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**Reference:**")
        st.info(ref_transcript)
    with t2:
        st.markdown("**Your speech:**")
        st.info(usr_transcript)

    # ── Word-level Feedback ───────────────────────────────────────────────────
    st.markdown("<div class='section-header'>🔤 Word-level Feedback</div>", unsafe_allow_html=True)

    chips_html = ""
    missed, correct, partial = [], [], []

    for item in word_scores["words"]:
        word  = item["word"]
        score = item["score"]
        if score >= 80:
            chips_html += f"<span class='word-chip good'>✓ {word}</span>"
            correct.append(word)
        elif score >= 50:
            chips_html += f"<span class='word-chip ok'>~ {word}</span>"
            partial.append(word)
        else:
            chips_html += f"<span class='word-chip poor'>✗ {word}</span>"
            missed.append(word)

    st.markdown(chips_html, unsafe_allow_html=True)
    st.caption("🟢 Correct (≥80%)   🟡 Needs work (50–79%)   🔴 Missed / wrong (<50%)")

    # ── Tips ──────────────────────────────────────────────────────────────────
    if missed or partial:
        st.markdown("<div class='section-header'>💡 Improvement Tips</div>", unsafe_allow_html=True)
        if missed:
            st.markdown(f"<div class='tip-box'>❌ <b>Focus on these words:</b> {', '.join(missed)}<br>Try saying them slowly, syllable by syllable.</div>", unsafe_allow_html=True)
        if partial:
            st.markdown(f"<div class='tip-box'>⚠️ <b>Almost there:</b> {', '.join(partial)}<br>You're close — listen to the reference and repeat 3×.</div>", unsafe_allow_html=True)
        if accuracy >= 75:
            st.markdown("<div class='tip-box'>🌟 <b>Great job overall!</b> Fine-tune the flagged words and you'll nail it.</div>", unsafe_allow_html=True)
    else:
        st.success("🎉 Perfect pronunciation! All words matched the reference.")

    # ── Waveform & Pitch ──────────────────────────────────────────────────────
    if show_wave:
        st.markdown("<div class='section-header'>〰️ Waveforms</div>", unsafe_allow_html=True)
        w1, w2 = st.columns(2)
        with w1:
            st.markdown("**Reference**")
            st.pyplot(plot_waveform(ref_audio_path, "Reference"))
        with w2:
            st.markdown("**Your Speech**")
            st.pyplot(plot_waveform(user_audio_path, "Your Speech"))

    if show_pitch:
        st.markdown("<div class='section-header'>🎵 Pitch Comparison</div>", unsafe_allow_html=True)
        st.pyplot(plot_pitch(ref_audio_path, user_audio_path))

    # ── Session History ───────────────────────────────────────────────────────
    if "history" not in st.session_state:
        st.session_state.history = []
    st.session_state.history.append({
        "accuracy": accuracy, "fluency": fluency, "rhythm": rhythm_sim
    })

    if len(st.session_state.history) > 1:
        st.markdown("<div class='section-header'>📈 Your Progress</div>", unsafe_allow_html=True)
        st.pyplot(plot_scores(st.session_state.history))

    # Cleanup
    for p in [ref_audio_path, user_audio_path]:
        try: os.unlink(p)
        except: pass
