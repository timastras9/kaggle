"""
VoiceTriage AI - Gradio Demo Application

Voice-enabled offline triage assistant for resource-limited clinical settings.
MedGemma Impact Challenge 2026
"""
import gradio as gr
import numpy as np
import librosa
from typing import Tuple, Optional

from transcriber import MedicalTranscriber
from triage_engine import TriageEngine


class VoiceTriageAI:
    """
    Complete voice-enabled triage assistant.

    Pipeline: Voice → MedASR → MedGemma → Triage + Clinical Notes
    """

    def __init__(self):
        """Initialize all components."""
        print("="*60)
        print("VOICETRIAGE AI - Initializing")
        print("="*60)

        print("\n[1/2] Loading MedASR...")
        self.transcriber = MedicalTranscriber()

        print("\n[2/2] Loading MedGemma...")
        self.triage_engine = TriageEngine()

        print("\n" + "="*60)
        print("VoiceTriage AI Ready!")
        print("="*60)

    def process_audio(self, audio: Tuple[int, np.ndarray]) -> Tuple[str, str, str]:
        """
        Process audio input through complete pipeline.

        Args:
            audio: Tuple of (sample_rate, audio_array)

        Returns:
            Tuple of (transcript, triage_assessment, clinical_note)
        """
        if audio is None:
            return "Please record or upload audio.", "", ""

        sample_rate, audio_array = audio

        # Convert to float32 and normalize
        if audio_array.dtype == np.int16:
            audio_array = audio_array.astype(np.float32) / 32768.0
        elif audio_array.dtype == np.int32:
            audio_array = audio_array.astype(np.float32) / 2147483648.0

        # If stereo, convert to mono
        if len(audio_array.shape) > 1:
            audio_array = audio_array.mean(axis=1)

        # Step 1: Transcribe
        transcript = self.transcriber.transcribe_array(audio_array, sample_rate)

        if not transcript or len(transcript.strip()) < 5:
            return "Could not transcribe audio. Please try again.", "", ""

        # Step 2: Triage
        triage_result = self.triage_engine.triage(transcript)

        # Step 3: Generate HPI
        hpi = self.triage_engine.generate_hpi(transcript)

        # Format triage output
        triage_output = []
        if triage_result.detected_red_flags:
            triage_output.append("⚠️ RED FLAGS DETECTED: " + ", ".join(triage_result.detected_red_flags))
            triage_output.append("")
        triage_output.append(triage_result.assessment)

        return transcript, "\n".join(triage_output), hpi

    def process_text(self, text: str) -> Tuple[str, str]:
        """
        Process text input directly.

        Args:
            text: Patient presentation text

        Returns:
            Tuple of (triage_assessment, clinical_note)
        """
        if not text or len(text.strip()) < 10:
            return "Please enter a patient presentation.", ""

        # Triage
        triage_result = self.triage_engine.triage(text)

        # Generate HPI
        hpi = self.triage_engine.generate_hpi(text)

        # Format output
        triage_output = []
        if triage_result.detected_red_flags:
            triage_output.append("⚠️ RED FLAGS DETECTED: " + ", ".join(triage_result.detected_red_flags))
            triage_output.append("")
        triage_output.append(triage_result.assessment)

        return "\n".join(triage_output), hpi


def create_demo(voicetriage: VoiceTriageAI) -> gr.Blocks:
    """Create Gradio demo interface."""

    with gr.Blocks(
        title="VoiceTriage AI",
        theme=gr.themes.Soft(),
        css="""
        .red-flag { color: #dc3545; font-weight: bold; }
        .esi-1 { background-color: #dc3545; color: white; padding: 5px; }
        .esi-2 { background-color: #fd7e14; color: white; padding: 5px; }
        .esi-3 { background-color: #ffc107; padding: 5px; }
        .esi-4 { background-color: #28a745; color: white; padding: 5px; }
        .esi-5 { background-color: #17a2b8; color: white; padding: 5px; }
        """
    ) as demo:

        gr.Markdown("""
        # 🏥 VoiceTriage AI

        ### Voice-Enabled Offline Triage Assistant

        Speak or type a patient presentation to receive:
        - **Triage Level** (ESI 1-5)
        - **Red Flag Detection**
        - **Structured Clinical Note**

        *Powered by MedASR + MedGemma 4B | Runs 100% Offline*

        ---
        """)

        with gr.Tab("🎤 Voice Input"):
            gr.Markdown("Record or upload a clinical presentation (verbal handoff, patient description)")

            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="numpy",
                label="Patient Presentation Audio"
            )

            voice_btn = gr.Button("🔊 Process Voice", variant="primary", size="lg")

            with gr.Row():
                with gr.Column():
                    transcript_output = gr.Textbox(
                        label="📝 Transcription",
                        lines=4,
                        show_copy_button=True
                    )

            with gr.Row():
                with gr.Column():
                    triage_output_voice = gr.Textbox(
                        label="🚨 Triage Assessment",
                        lines=12,
                        show_copy_button=True
                    )
                with gr.Column():
                    hpi_output_voice = gr.Textbox(
                        label="📋 Clinical Note",
                        lines=12,
                        show_copy_button=True
                    )

            voice_btn.click(
                voicetriage.process_audio,
                inputs=[audio_input],
                outputs=[transcript_output, triage_output_voice, hpi_output_voice]
            )

        with gr.Tab("⌨️ Text Input"):
            gr.Markdown("Type or paste a patient presentation")

            text_input = gr.Textbox(
                label="Patient Presentation",
                placeholder="Example: 65 year old male with chest pain for 2 hours, radiating to left arm, diaphoretic...",
                lines=6
            )

            text_btn = gr.Button("📝 Process Text", variant="primary", size="lg")

            with gr.Row():
                with gr.Column():
                    triage_output_text = gr.Textbox(
                        label="🚨 Triage Assessment",
                        lines=12,
                        show_copy_button=True
                    )
                with gr.Column():
                    hpi_output_text = gr.Textbox(
                        label="📋 Clinical Note",
                        lines=12,
                        show_copy_button=True
                    )

            text_btn.click(
                voicetriage.process_text,
                inputs=[text_input],
                outputs=[triage_output_text, hpi_output_text]
            )

            # Example cases
            gr.Markdown("### Example Cases")
            gr.Examples(
                examples=[
                    ["65 year old male with substernal chest pressure for 2 hours. Radiates to left arm and jaw. Diaphoretic. History of hypertension and diabetes. Pain is 8/10."],
                    ["28 year old female with runny nose and sore throat for 3 days. No fever. Mild cough. Taking OTC cold medicine."],
                    ["45 year old female with sudden severe headache, worst of her life, started 1 hour ago. Associated neck stiffness."],
                    ["30 year old male with ankle sprain after basketball. Can bear weight. Mild swelling. No deformity."],
                ],
                inputs=text_input,
                label="Click to load example"
            )

        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
            ## About VoiceTriage AI

            ### Problem
            - **Triage errors** are a leading cause of adverse events in emergency departments
            - **Rural and resource-limited clinics** often lack experienced triage nurses
            - **Voice documentation** is faster but requires accurate transcription

            ### Solution
            VoiceTriage AI combines:
            - **MedASR** - Medical speech recognition (58% fewer errors than Whisper)
            - **MedGemma 4B** - Medical reasoning for triage classification

            ### Features
            | Feature | Description |
            |---------|-------------|
            | Voice Input | Speak patient presentation naturally |
            | ESI Triage | Emergency Severity Index levels 1-5 |
            | Red Flag Detection | Automatic identification of critical symptoms |
            | Clinical Notes | Structured HPI in OLDCARTS format |
            | Offline | Runs 100% locally, no internet needed |

            ### ESI Reference
            | Level | Description | Examples |
            |-------|-------------|----------|
            | 1 | Resuscitation | Cardiac arrest, unresponsive |
            | 2 | Emergent | Chest pain, stroke symptoms |
            | 3 | Urgent | Abdominal pain, high fever |
            | 4 | Less Urgent | Minor laceration, sprain |
            | 5 | Non-Urgent | Cold symptoms, refill request |

            ---

            **MedGemma Impact Challenge 2026**

            *Disclaimer: This is an AI-assisted tool for educational/demonstration purposes.
            All clinical decisions require verification by qualified healthcare professionals.*
            """)

        gr.Markdown("""
        ---
        ⚠️ **Disclaimer:** AI-generated content requires clinical verification.
        Not intended for actual clinical use without professional oversight.

        *VoiceTriage AI - MedGemma Impact Challenge 2026*
        """)

    return demo


def main():
    """Main entry point."""
    # Initialize pipeline
    voicetriage = VoiceTriageAI()

    # Create and launch demo
    demo = create_demo(voicetriage)
    demo.launch(
        share=True,  # Create public link
        server_name="0.0.0.0",  # Allow external access
        server_port=7860
    )


if __name__ == "__main__":
    main()
