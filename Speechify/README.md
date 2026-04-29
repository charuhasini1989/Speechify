# 🎙️ Speechify — AI Pronunciation Coach

A speech coaching web app that compares your pronunciation against a reference audio and gives you **word-level feedback** in real time.

Built with **faster-whisper · librosa · DTW · Streamlit** — no OpenAI API key needed.

---

## ✨ Features

- 🎤 Record or upload reference + your audio
- 📝 Automatic transcription via faster-whisper (runs locally)
- 🔤 Word-level accuracy scores using Levenshtein + SequenceMatcher alignment
- 🎵 Pitch contour comparison
- 〰️ Waveform visualisation
- 📈 Session progress tracking
- 💡 Actionable improvement tips

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/charuhasini1989/Speechify.git
cd Speechify

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## 🛠️ Tech Stack

| Component        | Technology                        |
|-----------------|-----------------------------------|
| Transcription   | faster-whisper (Whisper tiny/base/small) |
| Alignment       | Levenshtein distance + SequenceMatcher |
| Audio features  | librosa (pitch, rhythm, energy)   |
| Frontend        | Streamlit                         |
| Audio recording | audio-recorder-streamlit          |
| Visualisation   | matplotlib                        |

---

## 📁 Project Structure

```
Speechify/
├── app.py                  # Main Streamlit app
├── requirements.txt
├── utils/
│   ├── transcriber.py      # faster-whisper transcription
│   ├── aligner.py          # Word alignment & scoring
│   ├── features.py         # librosa acoustic features
│   └── visualizer.py       # Waveform, pitch, progress charts
└── README.md
```

---

## 👩‍💻 Author

**Charuhasini Gedela** — [linkedin.com/in/charuhasinii](https://linkedin.com/in/charuhasinii)

*Built as part of AI Speech research at Vicharanashala, IIT Ropar.*
