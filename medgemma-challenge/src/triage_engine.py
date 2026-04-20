"""
MedGemma-based triage and clinical note generation.
"""
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class TriageResult:
    """Result of triage assessment."""
    esi_level: Optional[int]
    assessment: str
    detected_red_flags: List[str]
    presentation: str


@dataclass
class FullAssessment:
    """Complete assessment result."""
    triage: TriageResult
    hpi: str


class TriageEngine:
    """MedGemma-based triage and clinical note generation."""

    # ESI (Emergency Severity Index) levels
    ESI_LEVELS = {
        1: "Resuscitation - Immediate life threat",
        2: "Emergent - High risk, severe pain/distress",
        3: "Urgent - Stable but needs prompt evaluation",
        4: "Less Urgent - Minor condition, 1-2 resources",
        5: "Non-Urgent - Minor condition, no resources needed"
    }

    # Red flag symptoms to detect
    RED_FLAGS = [
        "chest pain", "shortness of breath", "difficulty breathing",
        "severe headache", "worst headache", "thunderclap headache",
        "syncope", "loss of consciousness", "passed out", "fainted",
        "hemoptysis", "coughing blood", "vomiting blood", "hematemesis",
        "severe abdominal pain", "rigid abdomen",
        "stroke symptoms", "facial droop", "arm weakness", "slurred speech",
        "altered mental status", "confusion", "disoriented",
        "high fever", "temperature above 103", "febrile",
        "suicidal", "homicidal", "self-harm",
        "severe bleeding", "uncontrolled bleeding",
        "seizure", "convulsion"
    ]

    TRIAGE_PROMPT = """You are an experienced emergency triage nurse. Assess this patient presentation and provide triage classification.

Patient Presentation:
{presentation}

Provide your assessment in this exact format:

**ESI LEVEL:** [1-5]

**REASONING:** [2-3 sentences explaining the triage decision]

**RED FLAGS:** [List any concerning symptoms, or "None identified"]

**IMMEDIATE ACTIONS:** [What should happen right now]

**DISPOSITION:** [Where patient should go: Resuscitation bay / Acute care / Fast track / Waiting room]

ESI Reference:
1 = Resuscitation (cardiac arrest, severe trauma, unresponsive)
2 = Emergent (chest pain, stroke symptoms, severe distress)
3 = Urgent (stable but needs workup - abdominal pain, high fever)
4 = Less Urgent (minor injuries, simple laceration)
5 = Non-Urgent (cold symptoms, prescription refill)

Be conservative - when in doubt, triage higher."""

    HPI_PROMPT = """You are a clinical documentation specialist. Convert this verbal patient presentation into a structured clinical note.

Verbal Presentation:
{presentation}

Generate a structured note:

**CHIEF COMPLAINT:** [Primary symptom + duration in quotes]

**HPI:** [Narrative paragraph using OLDCARTS framework:
- Onset: When did it start?
- Location: Where is it?
- Duration: How long does it last?
- Character: What does it feel like?
- Aggravating/Alleviating: What makes it better/worse?
- Radiation: Does it spread anywhere?
- Timing: Constant or intermittent?
- Severity: Scale of 1-10?]

**PERTINENT POSITIVES:**
- [Symptom 1]
- [Symptom 2]

**PERTINENT NEGATIVES:**
- [Denied symptom 1]
- [Denied symptom 2]

**VITAL SIGNS:** [If mentioned, otherwise "Not provided"]

**ASSESSMENT:** [1-2 sentence clinical impression]

Be concise and use standard medical terminology."""

    def __init__(self, device: str = None):
        """
        Initialize triage engine with MedGemma.

        Args:
            device: 'cuda', 'cpu', or None for auto-detect
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = "google/medgemma-1.5-4b-it"

        print(f"Loading MedGemma 4B on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map=self.device
        )
        print("MedGemma loaded successfully")

    def _generate(self, prompt: str, max_tokens: int = 800) -> str:
        """Generate text from prompt."""
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False
            )

        generated_ids = output_ids[:, inputs["input_ids"].shape[-1]:]
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    def detect_red_flags(self, text: str) -> List[str]:
        """
        Detect red flag symptoms in text.

        Args:
            text: Patient presentation text

        Returns:
            List of detected red flags
        """
        text_lower = text.lower()
        found = [flag for flag in self.RED_FLAGS if flag in text_lower]
        return found

    def triage(self, presentation: str) -> TriageResult:
        """
        Perform triage assessment.

        Args:
            presentation: Patient presentation text

        Returns:
            TriageResult with assessment details
        """
        # Detect red flags first
        red_flags = self.detect_red_flags(presentation)

        # Generate triage assessment
        prompt = self.TRIAGE_PROMPT.format(presentation=presentation)
        assessment = self._generate(prompt, max_tokens=600)

        # Try to extract ESI level from assessment
        esi_level = None
        for level in [1, 2, 3, 4, 5]:
            if f"**ESI LEVEL:** {level}" in assessment or f"ESI LEVEL: {level}" in assessment:
                esi_level = level
                break

        return TriageResult(
            esi_level=esi_level,
            assessment=assessment,
            detected_red_flags=red_flags,
            presentation=presentation
        )

    def generate_hpi(self, presentation: str) -> str:
        """
        Generate structured HPI from presentation.

        Args:
            presentation: Patient presentation text

        Returns:
            Structured clinical note
        """
        prompt = self.HPI_PROMPT.format(presentation=presentation)
        return self._generate(prompt, max_tokens=800)

    def full_assessment(self, presentation: str) -> FullAssessment:
        """
        Perform complete triage + HPI generation.

        Args:
            presentation: Patient presentation text

        Returns:
            FullAssessment with triage and HPI
        """
        print("Performing triage assessment...")
        triage_result = self.triage(presentation)

        print("Generating structured HPI...")
        hpi = self.generate_hpi(presentation)

        return FullAssessment(
            triage=triage_result,
            hpi=hpi
        )


if __name__ == "__main__":
    # Quick test
    engine = TriageEngine()

    test_presentation = """
    65 year old male with substernal chest pressure for 2 hours.
    Radiates to left arm. Diaphoretic. History of hypertension.
    Pain is 8/10. Denies shortness of breath.
    """

    result = engine.full_assessment(test_presentation)

    print("\n" + "="*60)
    print("TRIAGE ASSESSMENT")
    print("="*60)
    print(f"ESI Level: {result.triage.esi_level}")
    print(f"Red Flags: {result.triage.detected_red_flags}")
    print(result.triage.assessment)

    print("\n" + "="*60)
    print("CLINICAL NOTE")
    print("="*60)
    print(result.hpi)
