"""
VoiceTriage AI - Interactive Clinical Interview
Gradio 6.x compatible version with TTS
"""
import gradio as gr
import numpy as np
import tempfile
import os
import subprocess
import asyncio
import threading
import mlx_whisper

from triage_mlx import TriageEngineMLX
from medications import extract_medications, correct_medications_in_text


def speak(text: str, compassionate: bool = False):
    """Text-to-speech with natural neural voice (Microsoft Edge TTS)."""
    import edge_tts

    # Clean text for speech
    clean = text.replace("**", "").replace("🩺", "").replace("✅", "").replace("💙", "").replace("💊", "")
    clean = clean.replace("🔴", "Level 1").replace("🟠", "Level 2")
    clean = clean.replace("🟡", "Level 3").replace("🟢", "Level 4").replace("🔵", "Level 5")

    # Jenny = warm friendly, Aria = professional - both very natural
    voice = "en-US-JennyNeural"
    rate = "-5%" if compassionate else "+5%"

    def _speak_thread():
        async def _speak():
            try:
                communicate = edge_tts.Communicate(clean, voice, rate=rate)
                temp_file = tempfile.mktemp(suffix=".mp3")
                await communicate.save(temp_file)
                subprocess.run(["afplay", temp_file], capture_output=True)
                os.unlink(temp_file)
            except:
                subprocess.run(["say", "-v", "Samantha", clean], capture_output=True)

        asyncio.run(_speak())

    # Run in background thread
    thread = threading.Thread(target=_speak_thread, daemon=True)
    thread.start()
    thread.join()  # Wait for speech to complete


class InteractiveTriageAI:
    """Interactive clinical interview system."""

    INTERVIEW_PROMPT = """You are an experienced, compassionate emergency triage nurse conducting a patient interview.
Based on what you know so far, ask ONE specific follow-up question to gather more clinical information.
Be warm and empathetic in your tone. Use natural, conversational language.

Patient information so far:
{history}

Ask a focused question about ONE of these (choose the most important missing info):
- Onset and duration
- Character/quality of symptoms
- Associated symptoms
- Severity (1-10)
- What makes it better or worse
- Past medical history
- Medications and allergies
- Mental health and safety
- Social history (smoking, alcohol, drugs)

Respond with ONLY the question. Be warm but concise.
If you have enough info (chief complaint, duration, severity, key symptoms, medical history), respond: READY_FOR_TRIAGE"""

    SUMMARY_PROMPT = """Based on this clinical interview, provide triage assessment.

Interview:
{transcript}

Format:
**ESI LEVEL:** [1-5]
**REASONING:** [2-3 sentences]
**RED FLAGS:** [list or None]
**CHIEF COMPLAINT:** [symptom + duration]
**HPI:** [brief narrative]
**DISPOSITION:** [Resuscitation/Acute care/Fast track/Waiting room]"""

    def __init__(self):
        print("=" * 60)
        print("VOICETRIAGE AI - Interactive Mode")
        print("=" * 60)

        print("\n[1/2] Initializing Whisper...")
        self.whisper_model = "mlx-community/whisper-base-mlx"

        print("\n[2/2] Loading MedGemma 4B...")
        self.triage = TriageEngineMLX()
        print("\nReady!")

    def transcribe(self, audio_path: str) -> str:
        result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=self.whisper_model)
        return result.get("text", "").strip()

    def get_next_question(self, history: list) -> str:
        history_text = "\n".join([f"- {item}" for item in history]) if history else "No information yet."
        prompt = self.INTERVIEW_PROMPT.format(history=history_text)
        response = self.triage._generate(prompt, max_tokens=100)
        return response.strip().split('\n')[0]

    def generate_assessment(self, history: list) -> str:
        transcript = "\n".join([f"- {item}" for item in history])
        prompt = self.SUMMARY_PROMPT.format(transcript=transcript)
        return self.triage._generate(prompt, max_tokens=600)

    def chat(self, message: str, history: list, interview_data: list):
        """Process chat message - Gradio 6 format."""
        if not message or len(message.strip()) < 2:
            return history, interview_data, ""

        # Correct medication spellings
        corrected_message = correct_medications_in_text(message)
        meds_found = extract_medications(message)

        interview_data = interview_data or []
        interview_data.append(f"Patient: {corrected_message}")

        # Log corrected medications
        if meds_found:
            med_names = [m["match"] for m in meds_found]
            print(f"Medications detected: {', '.join(med_names)}")

        # Get next question
        next_q = self.get_next_question(interview_data)

        if "READY_FOR_TRIAGE" in next_q:
            assessment = self.generate_assessment(interview_data)
            response = f"✅ **Assessment Complete**\n\n{assessment}"
            speak("Thank you for sharing all of that with me. I have what I need now. Here's your assessment, and someone from our team will be with you soon.", compassionate=True)
        else:
            interview_data.append(f"Nurse: {next_q}")
            response = f"🩺 {next_q}"
            # Use compassionate tone for sensitive questions
            is_sensitive = any(word in next_q.lower() for word in ["feel", "mood", "stress", "anxious", "depress", "hurt yourself", "safe", "alcohol", "drug"])
            speak(next_q, compassionate=is_sensitive)

        # Gradio 6 format: list of dicts with role/content
        history = history or []
        # Show corrected message with medication indicator if corrections were made
        display_message = corrected_message
        if meds_found and corrected_message != message:
            display_message = f"{corrected_message} 💊"
        history.append({"role": "user", "content": display_message})
        history.append({"role": "assistant", "content": response})

        return history, interview_data, ""

    def process_audio(self, audio, history, interview_data):
        """Process voice input."""
        if audio is None:
            return history or [], interview_data or [], ""

        try:
            sample_rate, audio_array = audio

            if audio_array.dtype == np.int16:
                audio_array = audio_array.astype(np.float32) / 32768.0
            elif audio_array.dtype == np.int32:
                audio_array = audio_array.astype(np.float32) / 2147483648.0

            if len(audio_array.shape) > 1:
                audio_array = audio_array.mean(axis=1)

            import soundfile as sf
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                temp_path = f.name
                sf.write(temp_path, audio_array, sample_rate)

            transcript = self.transcribe(temp_path)
            os.unlink(temp_path)

            if transcript:
                return self.chat(transcript, history, interview_data)

        except Exception as e:
            print(f"Audio error: {e}")

        return history or [], interview_data or [], ""

    def start_new(self):
        """Start new interview."""
        first_q = "Hi there. I'm your triage nurse, and I'm here to help you today. Take your time and tell me, what brings you in?"
        speak(first_q, compassionate=True)
        history = [{"role": "assistant", "content": f"🩺 {first_q}"}]
        data = [f"Nurse: {first_q}"]
        return history, data, ""

    def force_complete(self, history, interview_data):
        """Force completion."""
        if not interview_data:
            return history or [], ""

        assessment = self.generate_assessment(interview_data)
        history = history or []
        history.append({"role": "assistant", "content": f"✅ **Final Assessment**\n\n{assessment}"})
        return history, ""


def create_demo():
    print("Initializing VoiceTriage AI...")
    app = InteractiveTriageAI()

    with gr.Blocks(title="VoiceTriage AI") as demo:

        gr.HTML("""
        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin-bottom: 20px;">
            <h1 style="color: white; margin: 0; font-size: 2.5em;">🏥 VoiceTriage AI</h1>
            <p style="color: rgba(255,255,255,0.9); margin: 10px 0 0 0; font-size: 1.2em;">Interactive Clinical Interview Assistant</p>
        </div>
        """)

        interview_data = gr.State([])

        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="Clinical Interview",
                    height=450
                )

                with gr.Row():
                    msg = gr.Textbox(
                        placeholder="Type your response...",
                        label="Your Response",
                        scale=4
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                with gr.Row():
                    audio = gr.Audio(sources=["microphone"], type="numpy", label="🎤 Or speak")
                    voice_btn = gr.Button("🔊 Submit Voice")

                with gr.Row():
                    new_btn = gr.Button("🔄 New Interview")
                    done_btn = gr.Button("✅ Get Assessment", variant="primary")

            with gr.Column(scale=1):
                gr.HTML("""
                <div style="padding: 20px; background: #f8f9fa; border-radius: 10px;">
                    <h3 style="margin-top: 0;">📋 How It Works</h3>
                    <ol style="padding-left: 20px;">
                        <li>Answer the nurse's questions</li>
                        <li>Type or use voice input</li>
                        <li>Click "Get Assessment" when done</li>
                    </ol>
                    <hr>
                    <h4>ESI Triage Levels</h4>
                    <p>🔴 <b>1</b> - Resuscitation<br>
                    🟠 <b>2</b> - Emergent<br>
                    🟡 <b>3</b> - Urgent<br>
                    🟢 <b>4</b> - Less Urgent<br>
                    🔵 <b>5</b> - Non-Urgent</p>
                </div>
                """)

        # Events
        send_btn.click(app.chat, [msg, chatbot, interview_data], [chatbot, interview_data, msg])
        msg.submit(app.chat, [msg, chatbot, interview_data], [chatbot, interview_data, msg])
        voice_btn.click(app.process_audio, [audio, chatbot, interview_data], [chatbot, interview_data, msg])
        new_btn.click(app.start_new, outputs=[chatbot, interview_data, msg])
        done_btn.click(app.force_complete, [chatbot, interview_data], [chatbot, msg])

        demo.load(app.start_new, outputs=[chatbot, interview_data, msg])

        gr.HTML("""
        <div style="text-align: center; padding: 15px; color: #666; margin-top: 20px; border-top: 1px solid #eee;">
            ⚠️ AI demo - requires clinical verification | <b>MedGemma Impact Challenge 2026</b>
        </div>
        """)

    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)
