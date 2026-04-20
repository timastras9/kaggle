"""
MedGemma-based triage using MLX for Apple Silicon.
"""
import warnings
warnings.filterwarnings("ignore", message=".*mx.metal.device_info.*")

from mlx_lm import load, generate
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class TriageResult:
    """Result of triage assessment."""
    esi_level: Optional[int]
    assessment: str
    detected_red_flags: List[str]
    presentation: str


class TriageEngineMLX:
    """MedGemma triage engine using MLX for Apple Silicon."""

    # Red flag symptoms
    RED_FLAGS = [
        "chest pain", "shortness of breath", "difficulty breathing",
        "severe headache", "worst headache", "thunderclap headache",
        "syncope", "loss of consciousness", "passed out", "fainted",
        "hemoptysis", "coughing blood", "vomiting blood",
        "severe abdominal pain", "rigid abdomen",
        "stroke symptoms", "facial droop", "arm weakness", "slurred speech",
        "altered mental status", "confusion", "disoriented",
        "high fever", "suicidal", "homicidal",
        "severe bleeding", "uncontrolled bleeding", "seizure"
    ]

    TRIAGE_PROMPT = """You are an emergency triage nurse. Assess this patient and provide triage.

Patient: {presentation}

Respond with:
**ESI LEVEL:** [1-5]
**REASONING:** [2 sentences]
**RED FLAGS:** [list or None]
**DISPOSITION:** [Resuscitation/Acute care/Fast track/Waiting room]

ESI: 1=Resuscitation, 2=Emergent, 3=Urgent, 4=Less Urgent, 5=Non-Urgent
Be conservative - triage higher when uncertain."""

    HPI_PROMPT = """Convert this presentation into a clinical note.

Presentation: {presentation}

Format:
**CHIEF COMPLAINT:** [symptom + duration]
**HPI:** [OLDCARTS narrative]
**PERTINENT POSITIVES:** [bullets]
**PERTINENT NEGATIVES:** [bullets]
**ASSESSMENT:** [impression]"""

    def __init__(self, model_id: str = "mlx-community/medgemma-4b-it-4bit"):
        """
        Initialize with MLX model.

        Args:
            model_id: HuggingFace model ID (MLX format)
        """
        print(f"Loading {model_id}...")
        self.model, self.tokenizer = load(model_id)
        print("MedGemma MLX loaded!")

    def _generate(self, prompt: str, max_tokens: int = 500) -> str:
        """Generate text using MLX with repetition detection."""
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            verbose=False
        )

        # Clean up repetition patterns
        response = self._clean_repetition(response)
        return response

    def _clean_repetition(self, text: str) -> str:
        """Remove repetitive patterns from generated text."""
        import re

        # Detect repeated lines (like "---" repeated many times)
        lines = text.split('\n')
        cleaned_lines = []
        repeat_count = 0
        last_line = None

        for line in lines:
            stripped = line.strip()
            if stripped == last_line and stripped in ['---', '***', '===', '...', '']:
                repeat_count += 1
                if repeat_count > 3:  # Allow max 3 consecutive identical separators
                    continue
            else:
                repeat_count = 0
            cleaned_lines.append(line)
            last_line = stripped

        text = '\n'.join(cleaned_lines)

        # Remove trailing repeated patterns
        text = re.sub(r'(\n---){4,}', '\n---', text)
        text = re.sub(r'(-{3,}\n?){4,}', '---\n', text)

        # Trim excessive whitespace at end
        text = text.rstrip('\n-* ')

        return text

    def detect_red_flags(self, text: str) -> List[str]:
        """Detect red flag symptoms."""
        text_lower = text.lower()
        return [flag for flag in self.RED_FLAGS if flag in text_lower]

    def triage(self, presentation: str) -> TriageResult:
        """Perform triage assessment."""
        import re

        red_flags = self.detect_red_flags(presentation)

        prompt = self.TRIAGE_PROMPT.format(presentation=presentation)
        raw_response = self._generate(prompt, max_tokens=400)

        # Extract ESI level (try multiple patterns)
        esi_level = None
        patterns = [
            r'\*\*ESI LEVEL:\*\*\s*(\d)',
            r'ESI LEVEL:\s*(\d)',
            r'ESI:\s*(\d)',
            r'ESI Level[:\s]*(\d)',
        ]
        for pattern in patterns:
            match = re.search(pattern, raw_response, re.IGNORECASE)
            if match:
                esi_level = int(match.group(1))
                break

        # Clean up response - extract just the assessment portion
        assessment = raw_response

        # Remove "Example:" prefix if present
        if '**Example:**' in assessment:
            assessment = assessment.split('**Example:**')[1]
        elif 'Example:' in assessment:
            assessment = assessment.split('Example:')[1]

        # Stop at next patient marker
        if '**Patient:**' in assessment:
            assessment = assessment.split('**Patient:**')[0]

        return TriageResult(
            esi_level=esi_level,
            assessment=assessment.strip(),
            detected_red_flags=red_flags,
            presentation=presentation
        )

    def generate_hpi(self, presentation: str) -> str:
        """Generate structured clinical note."""
        prompt = self.HPI_PROMPT.format(presentation=presentation)
        return self._generate(prompt, max_tokens=600)


if __name__ == "__main__":
    # Quick test
    print("Testing MedGemma MLX...")
    engine = TriageEngineMLX()

    test = "65 year old male with chest pain for 2 hours, radiating to left arm, diaphoretic"

    print(f"\nTest: {test}")
    print("\n--- TRIAGE ---")
    result = engine.triage(test)
    print(f"ESI: {result.esi_level}")
    print(f"Flags: {result.detected_red_flags}")
    print(result.assessment)

    print("\n--- HPI ---")
    hpi = engine.generate_hpi(test)
    print(hpi)
