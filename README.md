<div align="center">

<img src="assets/banner.svg" alt="VoiceGuard AI banner" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.12-FF6B1A?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-202020?style=for-the-badge&logo=fastapi&logoColor=FFD93D)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--SE_CNN-FF6B1A?style=for-the-badge&logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/Status-Exploratory-FFD93D?style=for-the-badge&labelColor=202020)
![License](https://img.shields.io/badge/License-MIT-202020?style=for-the-badge)

**[Overview](#-overview) · [Pipeline](#-how-it-works) · [Risk Engine](#-risk-engine) · [Quick Start](#-quick-start) · [API](#-api) · [Limitations](#-honest-limitations)**

</div>

---

## 🎙️ Overview

AI-generated voices can now imitate real people, which makes impersonation, scams and misinformation easier. **VoiceGuard AI** is an interactive audio-forensics workspace. You upload a recording or use your microphone, and it combines **three independent signals** into one explainable report.

| Capability | What it does |
|---|---|
| 🧠 **Deepfake concern detection** | ResNet-SE CNN + Random Forest / Gradient Boosting + DSP indicators |
| 👥 **Speaker diarization** | Estimates *who spoke when* (Speaker 1, Speaker 2, …) |
| 🌍 **Language detection** | Spoken-language estimate for English, Hindi and Bengali |
| 🎤 **Live microphone analysis** | AudioWorklet capture, chunk-based analysis, full-session analysis on stop |
| 📄 **Forensic report** | Printable HTML report and JSON report with evidence and limitations |

> [!IMPORTANT]
> VoiceGuard AI is an **exploratory analysis tool**, not a validated fraud-prevention system. Its score is a concern index, not proof that a voice is real or fake.

---

## ⚙️ How It Works

<img src="assets/pipeline.svg" alt="VoiceGuard AI pipeline: input, preprocessing, features, AI analysis, risk fusion, report" width="100%"/>

```mermaid
flowchart TD
    A[Frontend<br/>HTML · CSS · JavaScript · Web Audio API] --> B[Backend<br/>Python · FastAPI · Uvicorn]
    B --> C[Audio Processing<br/>Librosa · NumPy · SciPy · SoundFile<br/>16 kHz mono]
    C --> D1[Deep Learning<br/>Mel-spectrogram → ResNet-SE CNN]
    C --> D2[Machine Learning<br/>142 acoustic features → RF + Gradient Boosting]
    C --> D3[DSP<br/>Acoustic signal indicators]
    C --> S[Speaker diarization · Language detection]
    D1 --> F[Risk Fusion]
    D2 --> F
    D3 --> F
    F --> R[Report<br/>Risk · Speakers · Language · Evidence]
    S --> R
```

---

## 🎯 Risk Engine

<img src="assets/risk.svg" alt="CNN 50 percent, ML 30 percent, DSP 20 percent fused into LOW, MEDIUM or HIGH concern" width="100%"/>

Within each analysis window, the three signals are combined as:

```text
R = 100 × (0.50·CNN + 0.30·ML + 0.20·DSP)
```

| Score | Level |
|---|---|
| 0 – 29 | 🟡 **LOW** |
| 30 – 69 | 🟠 **MEDIUM** |
| 70 – 100 | ⚫ **HIGH** |
| No usable evidence | **INSUFFICIENT EVIDENCE** (score is `null`) |

Short or unusable speech, missing models, noise, clipping and model disagreement can lower confidence or withhold a score. **A low score is not proof of human origin.**

---

## 🧰 Tech Stack

| Layer | Technologies |
|---|---|
| Frontend | HTML5, CSS3, JavaScript, Web Audio API, AudioWorklet, Canvas, SVG |
| Backend | Python, FastAPI, Uvicorn |
| Audio | Librosa, NumPy, SciPy, SoundFile |
| Deep learning | PyTorch, ResNet-SE CNN on Mel-spectrograms |
| Classic ML | scikit-learn: Random Forest + Gradient Boosting (soft voting) |
| Speech | Faster-Whisper (language ID), sherpa-onnx (speaker diarization), optional pyannote |
| Deployment | GitHub Pages (frontend) + Render (backend) |

---

## 🚀 Quick Start

Use **Python 3.12**. From the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

Open **http://127.0.0.1:8000**. On Windows you can also run `run_voiceguard.bat`.

<details>
<summary><b>CPU-only PyTorch</b></summary>

Install the official CPU wheel before the requirements:

```powershell
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```
</details>

<details>
<summary><b>Speaker diarization models (sherpa-onnx)</b></summary>

After installing the main requirements:

```powershell
python scripts/setup_speech_models.py --install-runtime
```

Then restart `python main.py`. No models are downloaded during analysis.
</details>

<details>
<summary><b>Language detection (Faster-Whisper)</b></summary>

Use a local **multilingual** CTranslate2 Whisper model, not an English-only `.en` model:

```powershell
.venv\Scripts\python -m pip install "faster-whisper>=1.1,<2"
$env:VOICEGUARD_LANGUAGE_MODEL = 'C:\path\to\local-multilingual-whisper-model'
.venv\Scripts\python main.py
```
</details>

> [!NOTE]
> Opening `index.html` directly gives only the interface. Serve the interface and API together. Microphone capture needs `localhost` or HTTPS.

---

## 🔌 API

| Route | Purpose |
|---|---|
| `GET /api/health` | Loaded capabilities and limits |
| `GET /api/models` | Model availability |
| `POST /api/analyze` | Full audio analysis |
| `POST /api/analyze-chunk` | Live microphone window |
| `POST /api/live-sessions` | Start a live session |
| `POST /api/jobs` · `GET /api/jobs/{token}` | Background analysis and progress |
| `GET /api/forensic-report/{token}` | Download JSON report |
| `POST /api/speaker-diarization` | Speaker analysis |
| `POST /api/language-detection` | Language analysis |

The full route list is in the original project documentation. Use **one Uvicorn worker**, because jobs and live sessions are kept in memory.

---

## 🔒 Privacy

- Supported inputs: WAV, MP3, FLAC, OGG, AIFF. Limits: 25 MB, 120 seconds, live windows up to 12 seconds.
- No audio is sent to a third-party API. Analysis creates no permanent audio files.
- Reports expire after about 15 minutes. Live session audio lives only in server memory.
- Remote access requires `VOICEGUARD_API_KEY`. Never put a secret in frontend files.

---

## ⚠️ Honest Limitations

- No field accuracy or calibrated confidence percentage is claimed. The supplied models were trained on a small development dataset.
- The models flag acoustic concern. They do not separately classify cloning, voice conversion and other editing.
- Speaker counts and labels are estimates, not identity verification. Similar or short voices can merge or split.
- Language detection needs sufficiently long, clear audio. Interface language is independent of spoken language.
- Vocal measurements are signal analysis, not medical or psychological diagnosis.
- Always verify important audio through an independent channel.

---

## ✅ Testing

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest tests -q
```

See `VALIDATION.md` and `DETECTION-VALIDATION.md` for run results and remaining limits.

---

## 🗺️ Roadmap

Planned improvements, not completed features: more reliable live detection, more consistent speaker diarization, better multilingual recognition, larger and more diverse training data, faster inference, explainable reports and mobile integration.

---

## 👩‍💻 About the Author

<div align="center">

<img src="assets/author.svg" alt="Supriya Karmakar: B.Tech CSE (AI) student at UEM Kolkata" width="100%"/>

<br/><br/>

<a href="https://www.instagram.com/supriya_karmakarr"><img src="assets/instagram.svg" alt="Instagram @supriya_karmakarr" height="48"/></a>
&nbsp;
<a href="https://github.com/supriyakarmakarr"><img src="assets/github.svg" alt="GitHub supriyakarmakarr" height="48"/></a>

<br/><br/>

**Trust the Voice. Verify the Signal.**

</div>
