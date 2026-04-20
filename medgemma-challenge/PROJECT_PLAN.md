# VoiceTriage AI - Project Plan

## Concept

**Voice-enabled offline triage assistant for resource-limited clinical settings**

A clinician speaks patient symptoms → MedASR transcribes → MedGemma reasons → Triage level + clinical notes generated

### Why This Wins

| Criteria | How We Score |
|----------|--------------|
| **Effective use of HAI-DEF** | MedASR + MedGemma 4B combined pipeline |
| **Problem significance** | Triage errors kill; rural clinics lack specialists |
| **Real-world impact** | Works offline, no internet needed |
| **Technical feasibility** | 4B model runs on laptop GPU |
| **Execution** | Clean demo, clear video, working code |

### Special Prize Targets
- **Edge AI Deployment** - Runs locally, no cloud
- **Novel Adaptation** - Voice-first medical AI (underexplored)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      VoiceTriage AI                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  [Microphone] ──► [MedASR] ──► [Transcript]                    │
│                                     │                           │
│                                     ▼                           │
│                            [MedGemma 4B-IT]                     │
│                                     │                           │
│                    ┌────────────────┼────────────────┐          │
│                    ▼                ▼                ▼          │
│              [Triage Level]  [Structured HPI]  [Red Flags]     │
│                    │                │                │          │
│                    └────────────────┼────────────────┘          │
│                                     ▼                           │
│                         [Clinical Note Output]                  │
│                                     │                           │
│                         [Text-to-Speech Summary]                │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

ALL RUNS LOCALLY - NO INTERNET REQUIRED
```

---

## Features

### Core (MVP)
1. **Voice Input** - Record clinician describing patient
2. **Medical Transcription** - MedASR with medical terminology
3. **Triage Classification** - ESI levels 1-5
4. **Structured HPI Generation** - OLDCARTS format
5. **Red Flag Detection** - Chest pain, dyspnea, etc.

### Stretch Goals
- Image input (X-ray analysis with voice description)
- Multi-language support
- Export to EHR formats (FHIR)
- Audio playback of summary

---

## Triage Levels (ESI - Emergency Severity Index)

| Level | Description | Examples | Action |
|-------|-------------|----------|--------|
| **1** | Resuscitation | Cardiac arrest, severe trauma | Immediate |
| **2** | Emergent | Chest pain, stroke symptoms | <10 min |
| **3** | Urgent | Abdominal pain, high fever | 30 min |
| **4** | Less Urgent | Minor laceration, sprain | 60 min |
| **5** | Non-Urgent | Cold symptoms, prescription refill | 120 min |

---

## Technical Stack

```
MedASR          - Speech recognition (medical fine-tuned)
MedGemma 4B-IT  - Reasoning & note generation
Gradio          - Demo UI
PyAudio         - Audio capture
torch           - Inference
```

### Hardware Requirements (Edge Deployment)
- GPU: 8GB+ VRAM (RTX 3060 or better, or Mac M1+)
- RAM: 16GB+
- Storage: ~10GB for models
- No internet after model download

---

## File Structure

```
voicetriage-ai/
├── src/
│   ├── __init__.py
│   ├── transcriber.py      # MedASR wrapper
│   ├── triage_engine.py    # MedGemma reasoning
│   ├── note_generator.py   # Clinical note formatting
│   └── app.py              # Gradio interface
├── models/                 # Downloaded models (gitignored)
├── data/
│   ├── red_flags.json      # Red flag symptom list
│   └── triage_prompts.json # Prompt templates
├── demo/
│   ├── sample_audio/       # Test recordings
│   └── screenshots/        # For writeup
├── docs/
│   ├── technical_overview.md  # 3-page writeup
│   └── video_script.md        # 3-min demo script
├── notebooks/
│   └── development.ipynb   # Kaggle notebook version
├── requirements.txt
└── README.md
```

---

## Development Timeline

### Week 1 (Feb 2-8)
- [ ] Set up MedASR locally
- [ ] Set up MedGemma 4B locally
- [ ] Build basic voice → text → triage pipeline
- [ ] Test on sample cases

### Week 2 (Feb 9-15)
- [ ] Build Gradio UI
- [ ] Add structured HPI generation
- [ ] Add red flag detection
- [ ] Optimize for edge (quantization if needed)

### Week 3 (Feb 16-24)
- [ ] Polish UI/UX
- [ ] Record demo video (3 min)
- [ ] Write technical overview (3 pages)
- [ ] Create Kaggle notebook version
- [ ] Submit!

---

## Sample Prompts

### Triage Classification Prompt
```
You are an experienced emergency triage nurse. Based on the patient presentation,
assign an ESI (Emergency Severity Index) triage level from 1-5.

Patient Presentation:
{transcribed_text}

Respond with:
1. ESI Level (1-5)
2. Reasoning (2-3 sentences)
3. Red Flags Identified (list)
4. Recommended Actions

ESI Levels:
1 = Resuscitation (immediate life threat)
2 = Emergent (high risk, severe pain)
3 = Urgent (stable but needs workup)
4 = Less Urgent (minor, 1-2 resources)
5 = Non-Urgent (no resources needed)
```

### Clinical Note Prompt
```
You are a clinical documentation specialist. Convert this verbal patient
presentation into a structured clinical note.

Verbal Presentation:
{transcribed_text}

Generate a note with:
**CHIEF COMPLAINT:** [Primary symptom + duration]

**HPI:** [Narrative using OLDCARTS: Onset, Location, Duration, Character,
Aggravating/Alleviating, Radiation, Timing, Severity]

**PERTINENT POSITIVES:** [Bullet list]

**PERTINENT NEGATIVES:** [Bullet list]

**ASSESSMENT:** [Clinical impression]

**TRIAGE RECOMMENDATION:** [ESI level with reasoning]
```

---

## Evaluation Metrics (for writeup)

1. **Transcription Accuracy** - WER on medical dictation
2. **Triage Accuracy** - Agreement with expert triage nurses
3. **Latency** - Time from speech end to output
4. **Offline Capability** - Confirm no network calls

---

## Differentiation from Competitors

| Feature | PrimaCare AI | NeuroVox | **VoiceTriage AI** |
|---------|--------------|----------|-------------------|
| Voice Input | No | No | **Yes (MedASR)** |
| Offline | No | No | **Yes** |
| Triage Focus | General | Cognitive | **Emergency** |
| Edge Deploy | No | No | **Yes** |
| Multi-Agent | Yes | No | Simple (focused) |

---

## Next Steps

1. Download MedASR and MedGemma 4B models
2. Create basic pipeline in notebook
3. Test with sample audio
