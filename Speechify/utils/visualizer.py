import librosa
import librosa.display
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import List, Dict

DARK_BG   = "#0f0f1a"
ACCENT    = "#7c83fd"
ACCENT2   = "#f06292"
GRID_COL  = "#2a2a3e"
TEXT_COL  = "#cccccc"

def _style(fig, ax_list):
    fig.patch.set_facecolor(DARK_BG)
    for ax in ax_list:
        ax.set_facecolor(DARK_BG)
        ax.tick_params(colors=TEXT_COL, labelsize=8)
        ax.xaxis.label.set_color(TEXT_COL)
        ax.yaxis.label.set_color(TEXT_COL)
        ax.title.set_color(TEXT_COL)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COL)
        ax.grid(color=GRID_COL, linewidth=0.5)


def plot_waveform(audio_path: str, label: str = "Audio"):
    y, sr = librosa.load(audio_path, sr=16000)
    times = np.linspace(0, len(y) / sr, len(y))

    fig, ax = plt.subplots(figsize=(6, 2))
    ax.plot(times, y, color=ACCENT, linewidth=0.6, alpha=0.85)
    ax.fill_between(times, y, alpha=0.15, color=ACCENT)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(label)
    _style(fig, [ax])
    plt.tight_layout()
    return fig


def plot_pitch(ref_path: str, usr_path: str):
    ref_y, sr = librosa.load(ref_path, sr=16000)
    usr_y, _  = librosa.load(usr_path, sr=16000)

    ref_f0 = librosa.yin(ref_y, fmin=80, fmax=400, sr=sr)
    usr_f0 = librosa.yin(usr_y, fmin=80, fmax=400, sr=sr)

    ref_times = np.linspace(0, len(ref_y) / sr, len(ref_f0))
    usr_times = np.linspace(0, len(usr_y) / sr, len(usr_f0))

    # Silence unvoiced frames
    ref_f0[ref_f0 <= 0] = np.nan
    usr_f0[usr_f0 <= 0] = np.nan

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(ref_times, ref_f0, color=ACCENT,  linewidth=1.2, label="Reference", alpha=0.9)
    ax.plot(usr_times, usr_f0, color=ACCENT2, linewidth=1.2, label="Your Speech", alpha=0.9, linestyle="--")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pitch / Hz")
    ax.set_title("Pitch Contour Comparison")
    ax.legend(facecolor=DARK_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=8)
    _style(fig, [ax])
    plt.tight_layout()
    return fig


def plot_scores(history: List[Dict]):
    sessions  = list(range(1, len(history) + 1))
    accuracy  = [h["accuracy"]  for h in history]
    fluency   = [h["fluency"]   for h in history]
    rhythm    = [h["rhythm"]    for h in history]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(sessions, accuracy, marker="o", color=ACCENT,              label="Accuracy",  linewidth=2)
    ax.plot(sessions, fluency,  marker="s", color="#4caf50",           label="Fluency",   linewidth=2)
    ax.plot(sessions, rhythm,   marker="^", color=ACCENT2,             label="Rhythm",    linewidth=2)
    ax.set_xticks(sessions)
    ax.set_xlabel("Session")
    ax.set_ylabel("Score (%)")
    ax.set_title("Progress Over Sessions")
    ax.set_ylim(0, 105)
    ax.legend(facecolor=DARK_BG, edgecolor=GRID_COL, labelcolor=TEXT_COL, fontsize=8)
    _style(fig, [ax])
    plt.tight_layout()
    return fig
