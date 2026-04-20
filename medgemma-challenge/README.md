# VoiceTriage AI

**Voice-Enabled Offline Clinical Triage Assistant**

[![MedGemma Impact Challenge 2026](https://img.shields.io/badge/MedGemma-Impact%20Challenge%202026-blue)](https://www.kaggle.com/competitions/med-gemma-impact-challenge)

Offline voice triage AI that interviews patients and generates ESI assessments—all data stays on-device.

## Demo

[Watch Demo Video](https://www.loom.com/share/623557a2a9a642a7ad7c68009a7701de)

## Features

- **Voice Interface** - Natural conversation with speech recognition and neural TTS
- **35+ Clinical Questions** - Comprehensive triage interview covering all categories
- **Red Flag Detection** - Real-time detection of 11 critical conditions
- **Medication Database** - 300+ drugs with fuzzy spelling correction
- **ESI Triage Reports** - Standard emergency department format
- **100% Offline** - HIPAA-friendly, all processing on-device

## Tech Stack

| Component | Technology |
|-----------|------------|
| Medical AI | MedGemma 4B-IT (4-bit) |
| Framework | MLX (Apple Silicon) |
| Speech | MLX Whisper |
| TTS | Edge TTS (Jenny Neural) |
| Storage | SQLite |

## Quick Start

```bash
pip install -r requirements.txt
cd src
python3 voice_conversation.py
```

## Project Structure

```
├── src/
│   ├── voice_conversation.py  # Main voice triage
│   ├── triage_mlx.py          # MedGemma engine
│   ├── medications.py         # Drug database
│   └── app_mlx.py             # Web interface
├── notebooks/
│   └── VoiceTriage_AI_Colab.ipynb
└── docs/
    └── VoiceTriage_AI_Technical_Document.pdf
```

## Requirements

- macOS with Apple Silicon (M1/M2/M3)
- 16GB+ RAM
- Python 3.10+

---

*MedGemma Impact Challenge 2026 - Edge AI Deployment*
