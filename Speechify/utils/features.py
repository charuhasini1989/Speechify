import librosa
import numpy as np
from typing import Dict

def extract_features(audio_path: str, sr: int = 16000) -> Dict:
    """
    Extract acoustic features from an audio file.
    Returns fluency_score, rhythm_similarity, pitch stats, energy stats.
    """
    y, sr = librosa.load(audio_path, sr=sr)

    # ── Pitch (F0) via YIN ────────────────────────────────────────────────────
    f0 = librosa.yin(y, fmin=80, fmax=400, sr=sr)
    f0_voiced = f0[f0 > 0]
    pitch_mean   = float(np.mean(f0_voiced))   if len(f0_voiced) > 0 else 0.0
    pitch_std    = float(np.std(f0_voiced))    if len(f0_voiced) > 0 else 0.0
    pitch_range  = float(np.ptp(f0_voiced))    if len(f0_voiced) > 0 else 0.0

    # ── Energy / RMS ──────────────────────────────────────────────────────────
    rms         = librosa.feature.rms(y=y)[0]
    energy_mean = float(np.mean(rms))
    energy_std  = float(np.std(rms))

    # ── Fluency score: ratio of voiced frames (no long silences) ─────────────
    voiced_ratio  = len(f0_voiced) / max(len(f0), 1)
    fluency_score = round(min(voiced_ratio * 140, 100), 1)   # scale to 0-100

    # ── Rhythm: tempo regularity via beat strength ────────────────────────────
    onset_env     = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, _      = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    # Normalise tempo to a 0-100 rhythm score (ideal speech ~120-160 BPM)
    tempo_val     = float(tempo) if np.isscalar(tempo) else float(tempo[0])
    rhythm_sim    = round(max(0, 100 - abs(tempo_val - 140) * 0.6), 1)

    # ── Zero-crossing rate (articulation clarity) ─────────────────────────────
    zcr           = librosa.feature.zero_crossing_rate(y)[0]
    zcr_mean      = float(np.mean(zcr))

    return {
        "pitch_mean":        pitch_mean,
        "pitch_std":         pitch_std,
        "pitch_range":       pitch_range,
        "energy_mean":       energy_mean,
        "energy_std":        energy_std,
        "fluency_score":     fluency_score,
        "rhythm_similarity": rhythm_sim,
        "zcr_mean":          zcr_mean,
        "duration_sec":      len(y) / sr,
    }
