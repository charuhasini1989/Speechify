import streamlit as st
from faster_whisper import WhisperModel

@st.cache_resource(show_spinner=False)
def load_model(model_size: str = "base"):
    """Load and cache the Whisper model."""
    return WhisperModel(model_size, device="cpu", compute_type="int8")

def transcribe_audio(audio_path: str, model_size: str = "base") -> str:
    """
    Transcribe an audio file using faster-whisper.
    Returns the full transcript as a lowercase stripped string.
    """
    model = load_model(model_size)
    segments, _ = model.transcribe(audio_path, beam_size=5, language="en")
    transcript = " ".join(seg.text.strip() for seg in segments)
    return transcript.strip().lower()
