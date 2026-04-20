# MedGemma Impact Challenge - Complete Guide

## Competition Overview

**Host:** Google Research
**Platform:** Kaggle (Hackathon format)
**Prize Pool:** $100,000 total
**Deadline:** February 24, 2026
**Results:** Expected March 2026

---

## Prize Breakdown

| Placement | Prize |
|-----------|-------|
| Main Track (4 placements) | $75,000 total |
| Special Awards | Additional prizes |

### Special Award Categories
- Agent-based workflows
- Novel fine-tuned model adaptations
- Edge AI deployment on local devices

**Note:** Teams can submit ONE main competition entry PLUS ONE special award category submission.

---

## Submission Requirements

Each submission must include:

1. **Video Demo** - 3 minutes or less
2. **Technical Overview** - Up to 3 pages written document
3. **Reproducible Source Code** - Must be runnable

Submit via **Kaggle Writeups** (can revise and resubmit before deadline).

---

## Evaluation Criteria (5 Dimensions)

| Criteria | Description |
|----------|-------------|
| **1. Effective use of HAI-DEF models** | How well you leverage MedGemma and related models |
| **2. Problem Significance** | Importance of the healthcare problem being addressed |
| **3. Real-World Impact** | Potential for actual deployment and benefit |
| **4. Technical Feasibility** | Can this actually work in practice? |
| **5. Execution & Communication** | Quality of implementation and presentation |

**Key insight:** Focus is on APPLICATION and INTEGRATION, not raw model benchmarks.

---

## Available Models (HAI-DEF Collection)

### MedGemma 1.5 4B (Primary)
**Best for:** Edge deployment, offline use, compute-efficient scenarios

**Capabilities:**
- Medical imaging: CT, MRI, X-ray, histopathology, dermatology, ophthalmology
- High-dimensional imaging volumes
- Longitudinal analysis (comparing X-rays over time)
- Anatomical localization in radiographs
- Medical document understanding
- Structured data extraction from lab reports
- Medical reasoning (MedQA benchmark: 69% accuracy)
- EHR question-answering (90% accuracy)

**Performance vs MedGemma 1.0:**
- CT disease classification: +3% (61%)
- MRI disease classification: +14% (65%)
- Lab report extraction: +18% F1 (78%)
- Chest X-ray anatomy localization: +35% IoU

### MedGemma 27B
**Best for:** Complex text-based reasoning tasks (requires more compute)

### MedASR (Speech Recognition)
**Best for:** Medical dictation transcription, voice-to-MedGemma pipelines

**Performance vs Whisper large-v3:**
- Chest X-ray dictations: 58% fewer errors (5.2% vs 12.5% WER)
- Medical benchmark: 82% fewer errors (5.2% vs 28.2% WER)

**Use cases:**
1. Transcribe clinician dictation
2. Voice prompts for MedGemma reasoning

---

## Suggested Use Cases

### From Competition Guidelines:
- Clinical workflow support tools
- Diagnostic assistance
- Patient communication aids
- Medical research tools

### Real-World Examples Already Built:
- **askCPG (Malaysia):** Conversational interface to 150+ clinical practice guidelines
- **Taiwan NHI:** Extracted data from 30,000+ pathology reports for lung cancer assessment

### High-Potential Ideas (Edge/Offline Focus):

1. **Rural/Low-connectivity Clinics**
   - Offline diagnostic support
   - No internet required

2. **Privacy-First Applications**
   - On-device processing
   - No data leaves the clinic

3. **Resource-Constrained Settings**
   - Runs on consumer hardware
   - Mobile/tablet deployment

4. **Workflow Integration**
   - DICOM support built-in
   - Fits existing clinical systems

---

## Winning Strategy

### What Judges Want:
1. **Novel application** - Not just a chatbot wrapper
2. **Real healthcare problem** - Specific, validated need
3. **Working demo** - Must actually function
4. **Clear communication** - 3-min video must be compelling
5. **Reproducible** - Code must run

### Differentiation Opportunities:

**Agent-Based Workflows (Special Prize)**
- Multi-step reasoning
- Tool use / function calling
- Autonomous clinical assistants

**Fine-Tuned Adaptations (Special Prize)**
- Domain-specific fine-tuning
- Rare disease specialization
- Regional/language adaptation

**Edge Deployment (Special Prize)**
- Mobile app
- Raspberry Pi / embedded
- Browser-based (WebGPU)

---

## Technical Setup

### Model Access:
- **Hugging Face:** https://huggingface.co/google/medgemma-1.5-4b-it
- **Google Cloud Vertex AI:** Available
- **DICOM Support:** Full native support

### Key Requirements:
- Must use at least ONE HAI-DEF model
- Code must be reproducible
- Models are free for research AND commercial use

### Important Limitation:
> "Models are not intended to be used without appropriate validation, adaptation and/or making meaningful modification by developers for their specific use case."

---

## Timeline

| Date | Milestone |
|------|-----------|
| Jan 13, 2026 | MedGemma 1.5 & MedASR released |
| **Feb 24, 2026** | **SUBMISSION DEADLINE** |
| March 2026 | Results announced |

**Time remaining:** ~3 weeks

---

## Resources

### Official Links:
- Competition: https://www.kaggle.com/competitions/med-gemma-impact-challenge
- Rules: https://www.kaggle.com/competitions/med-gemma-impact-challenge/rules
- MedGemma Model: https://huggingface.co/google/medgemma-1.5-4b-it
- Google Research Blog: https://research.google/blog/next-generation-medical-image-interpretation-with-medgemma-15-and-medical-speech-to-text-with-medasr/

### Starter Code:
- Test MedGemma: https://www.kaggle.com/code/gpreda/test-medgemma-specialized-multimodal-model
- RAG Starter: https://www.kaggle.com/code/masanakashima/medgemma-impact-rag-starter-v1

---

## Competitor Analysis (from downloaded notebooks)

### What Top Teams Are Building:

| Project | Approach | Special Award Target |
|---------|----------|---------------------|
| **PrimaCare AI** | Multi-agent diagnostic system (4 agents: Intake, Imaging, Reasoning, Guidelines) | Agentic Workflow |
| **NeuroVox** | Cognitive health monitoring | Novel Application |
| **MedGemma Nexus** | Clinical system | General |
| **CareBridge AI** | EHR Navigator Agent | Agentic Workflow |
| **MediScan AI** | Clinical insights tool | General |

### Key Patterns from Top Notebooks:

1. **Multi-Agent Architecture** (most differentiated)
   - IntakeAgent → ImagingAgent → ReasoningAgent → GuidelinesAgent
   - Orchestrator coordinates workflow
   - Each agent has specific role

2. **RAG for Clinical Guidelines** (highly valued)
   - Embed clinical practice guidelines
   - Retrieve relevant guidelines based on symptoms
   - Cite evidence levels (Level A/B/C)
   - Example: askCPG Malaysia showcase

3. **MedSigLIP for Image Classification**
   - Zero-shot classification
   - Labels: pneumonia, pleural effusion, cardiomegaly, etc.
   - Combined with MedGemma for detailed analysis

4. **Patient-Friendly Explanations**
   - Generate plain-language summaries
   - Separate from clinical assessment

5. **Quantitative Evaluation**
   - Accuracy, Precision, Recall, F1 metrics
   - Confusion matrices
   - Important for credibility

### Models Being Used:

```
google/medgemma-1.5-4b-it    - Main reasoning model
google/medsiglip-448         - Image classification
sentence-transformers        - RAG embeddings
```

---

## Winning Strategy Analysis

### Gaps in Current Competition:

1. **Edge/Offline Deployment** - Few teams targeting this special prize
2. **Voice Integration (MedASR)** - Underutilized
3. **Fine-tuning** - Most using zero-shot only
4. **Specific Disease Focus** - Most are generic; specialization could win
5. **Non-English/Regional** - Language adaptation opportunity

### High-Impact Idea Candidates:

1. **Offline Rural Clinic Assistant**
   - Runs on laptop without internet
   - Targets Edge Deployment prize
   - Real problem in developing regions

2. **Voice-First Clinical Documentation**
   - MedASR → MedGemma pipeline
   - Hands-free for busy clinicians
   - Novel combination

3. **Specialized Diagnostic Tool**
   - Focus on ONE condition deeply (e.g., TB screening)
   - Fine-tune for that domain
   - Targets Fine-tuning prize

4. **Clinical Guidelines Chatbot**
   - RAG over major guidelines (ACC/AHA, IDSA, etc.)
   - Evidence-based recommendations
   - Cite sources

---

## Downloaded Resources

```
/Users/tim/kaggle/medgemma-challenge/
├── COMPETITION_GUIDE.md (this file)
└── notebooks/
    ├── medgemma-hai-def.ipynb              # HAI-DEF overview (88 votes)
    ├── medgemma-neurovox-cognitive-health-monitor-v6.ipynb  # Top submission
    ├── starter-nb-fine-tune-medgemma-1-5-for-detection.ipynb  # Fine-tuning guide
    ├── primacare-ai-multi-agent-diagnostic-system.ipynb  # Multi-agent architecture
    ├── medgemma-4b-ehr-navigator-agent-carebridge-ai.ipynb  # Agent example
    └── medgemma-impact-rag-starter-v1.ipynb  # RAG starter
```

---

## Next Steps

1. [x] ~~Fix Kaggle API token~~
2. [x] ~~Download starter notebooks~~
3. [ ] Decide on project idea (differentiation is key)
4. [ ] Set up local MedGemma environment
5. [ ] Prototype MVP
6. [ ] Add quantitative evaluation metrics
7. [ ] Record 3-min demo video
8. [ ] Write technical overview (3 pages)
9. [ ] Submit via Kaggle Writeups

**Deadline: February 24, 2026 (~3 weeks)**
