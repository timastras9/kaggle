"""
VoiceTriage AI - Comprehensive Clinical Interview

Full triage interview with dynamic follow-up questions.
Covers: Chief complaint, HPI, medical/surgical/family/social history,
medications, allergies, mental health, substance use, and more.
"""
import warnings
warnings.filterwarnings("ignore", message=".*mx.metal.device_info.*")
warnings.filterwarnings("ignore", message=".*deprecated.*")

import os
import random
import sqlite3
import subprocess
import tempfile
import time
import wave
from datetime import datetime

import numpy as np
import mlx_whisper

from triage_mlx import TriageEngineMLX
from medications import extract_medications, correct_medications_in_text

try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False


class ComprehensiveTriageAI:
    """Comprehensive triage interview with dynamic follow-ups."""

    # Core triage questions organized by category
    TRIAGE_SECTIONS = {
        "chief_complaint": [
            "What brings you to the emergency department today?",
            "When did this problem start?",
            "On a scale of 1 to 10, with 10 being the worst, how would you rate your discomfort right now?",
        ],
        "hpi_details": [
            "Can you describe exactly what you're feeling? What does it feel like?",
            "Where exactly is the problem located? Does it spread or radiate anywhere?",
            "Is it constant or does it come and go?",
            "What makes it better or worse?",
            "Have you tried anything to help it? Did it work?",
        ],
        "associated_symptoms": [
            "Are you having any other symptoms along with this? Things like fever, nausea, vomiting, or dizziness?",
            "Any chest pain, shortness of breath, or difficulty breathing?",
            "Any numbness, tingling, or weakness anywhere?",
            "Any changes in vision, speech, or balance?",
        ],
        "medical_history": [
            "Do you have any medical conditions we should know about? Things like diabetes, high blood pressure, heart disease, asthma, or seizures?",
            "Have you ever been hospitalized before? If so, what for?",
            "Have you had any surgeries in the past?",
        ],
        "medications": [
            "What medications do you currently take? Please include prescription, over-the-counter, and supplements.",
            "Have you taken all your medications as prescribed recently?",
            "Have any of your medications been changed recently?",
        ],
        "allergies": [
            "Do you have any allergies to medications, foods, or environmental things?",
            "If you have medication allergies, what happens when you take them?",
        ],
        "family_history": [
            "Is there any family history of heart disease, stroke, cancer, or diabetes?",
            "Any family history of blood clots or bleeding disorders?",
        ],
        "social_history": [
            "Do you smoke cigarettes or use tobacco products? If so, how much?",
            "Do you drink alcohol? If so, how often and how much?",
            "Do you use any recreational drugs or substances? This is confidential and important for your care.",
            "Have you used any IV drugs?",
        ],
        "mental_health": [
            "How has your mood been lately?",
            "Have you been feeling anxious, depressed, or overwhelmed?",
            "Are you having any thoughts of hurting yourself or others?",
            "Do you feel safe at home?",
        ],
        "recent_history": [
            "Have you been sick recently or had any infections?",
            "Any recent travel outside the country?",
            "Have you been around anyone who's been sick?",
            "Any recent injuries or accidents?",
        ],
        "women_specific": [
            "Is there any chance you could be pregnant?",
            "When was your last menstrual period?",
        ],
        "review_systems": [
            "Any headaches or changes in vision?",
            "Any cough, congestion, or sore throat?",
            "Any abdominal pain, nausea, vomiting, or diarrhea?",
            "Any urinary problems - burning, frequency, or blood in urine?",
            "Any skin rashes, wounds, or swelling?",
        ],
        "final": [
            "Is there anything else you think I should know about your health?",
            "Do you have any questions for me?",
        ]
    }

    # Red flags that trigger deeper questioning
    RED_FLAGS = {
        "chest pain": ["Is the pain crushing or pressure-like?", "Does it radiate to your arm, jaw, or back?", "Are you sweating or feeling nauseous with it?", "Have you ever had a heart attack before?"],
        "shortness of breath": ["Did this come on suddenly?", "Can you speak in full sentences?", "Are you coughing up any blood?", "Do you have any leg swelling or recent long travel?"],
        "headache": ["Is this the worst headache of your life?", "Did it come on suddenly like a thunderclap?", "Do you have any neck stiffness?", "Any fever or sensitivity to light?"],
        "suicidal": ["Do you have a plan to hurt yourself?", "Do you have access to weapons or medications?", "Have you attempted suicide before?", "Is there someone who can stay with you?"],
        "abdominal pain": ["Where exactly is the pain?", "Is it sharp or crampy?", "When did you last have a bowel movement?", "Any blood in your stool or vomit?"],
        "fever": ["How high has your temperature been?", "Any chills or rigors?", "Any rash?", "Any recent surgery or procedures?"],
        "weakness": ["Is the weakness on one side of your body?", "Can you smile and raise both arms?", "Is your speech slurred?", "When did this start exactly?"],
        "bleeding": ["How much blood have you lost?", "Are you on any blood thinners?", "Do you feel dizzy or lightheaded?", "Is the bleeding controlled now?"],
        "overdose": ["What did you take?", "How much did you take?", "When did you take it?", "Was this intentional?"],
        "alcohol": ["When was your last drink?", "Have you ever had seizures from withdrawal?", "Have you ever had DTs - delirium tremens?", "Do you need alcohol to stop your hands from shaking?"],
        "drugs": ["What substances do you use?", "When did you last use?", "Do you inject drugs?", "Have you ever overdosed before?"],
    }

    TRIAGE_PROMPT = """Create an emergency department triage assessment based on this patient interview.

PATIENT INTERVIEW:
{interview_data}

Write a concise triage report with these sections. Be specific and factual - only include information from the interview. Do not repeat sections or add extra formatting.

# TRIAGE ASSESSMENT - {timestamp}

**ESI Level:** [1-5] (1=Resuscitation, 2=Emergent, 3=Urgent, 4=Less Urgent, 5=Non-Urgent)

**Reasoning:** [2-3 sentences explaining the ESI level choice]

**Chief Complaint:** [main reason for visit with duration]

**History of Present Illness:** [OLDCARTS: Onset, Location, Duration, Character, Aggravating/Alleviating, Radiation, Timing, Severity]

**Past Medical History:** [conditions]

**Medications:** [current medications]

**Allergies:** [allergies and reactions]

**Social History:** [tobacco, alcohol, substance use]

**Mental Health:** [mood, depression/anxiety screening, SI/HI, safety]

**Review of Systems:** [positive and pertinent negative findings]

**Red Flags:** [critical findings or "None identified"]

**Assessment:** [clinical impression in 2-3 sentences]

**Disposition:** [Resuscitation Bay / Acute Care / Fast Track / Waiting Room]

**Recommended Workup:** [suggested tests/imaging]

**Provider Notes:** [important observations]

END OF REPORT"""

    def __init__(self, db_path: str = "triage_sessions.db"):
        print("\n" + "=" * 60)
        print("   VOICETRIAGE AI - Comprehensive Triage")
        print("=" * 60)

        self.db_path = db_path
        self._init_database()

        print("\n[1/2] Loading speech recognition (large model for accuracy)...")
        self.whisper_model = "mlx-community/whisper-small-mlx"  # Better accuracy than base

        print("[2/2] Loading MedGemma...")
        self.triage_engine = TriageEngineMLX()

        self.session_id = None
        self.interview_data = []
        self.red_flags_found = []
        self.patient_sex = None  # 'male' or 'female'

        # Pre-warm audio system for instant mic response
        self._init_audio_stream()

        print("\n✓ Ready!")
        print("=" * 60)

    def _init_database(self):
        """Initialize SQLite database."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS sessions
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      timestamp TEXT,
                      esi_level INTEGER,
                      chief_complaint TEXT,
                      status TEXT DEFAULT 'active')''')
        c.execute('''CREATE TABLE IF NOT EXISTS exchanges
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      session_id INTEGER,
                      category TEXT,
                      question TEXT,
                      answer TEXT,
                      timestamp TEXT,
                      is_followup INTEGER DEFAULT 0,
                      FOREIGN KEY(session_id) REFERENCES sessions(id))''')
        c.execute('''CREATE TABLE IF NOT EXISTS reports
                     (id INTEGER PRIMARY KEY AUTOINCREMENT,
                      session_id INTEGER,
                      report TEXT,
                      timestamp TEXT,
                      FOREIGN KEY(session_id) REFERENCES sessions(id))''')
        conn.commit()
        conn.close()

    def speak(self, text: str, compassionate: bool = False):
        """Text-to-speech with natural neural voice (Microsoft Edge TTS)."""
        import asyncio
        import edge_tts

        clean = text.replace("**", "").replace("*", "").replace("#", "").replace("💙", "").replace("💊", "")

        # Jenny = warm friendly female voice, very natural
        voice = "en-US-JennyNeural"
        rate = "-5%" if compassionate else "+5%"

        async def _speak():
            try:
                communicate = edge_tts.Communicate(clean, voice, rate=rate)
                temp_file = tempfile.mktemp(suffix=".mp3")
                await communicate.save(temp_file)
                subprocess.run(["afplay", temp_file], capture_output=True)
                os.unlink(temp_file)
            except Exception as e:
                print(f"TTS error: {e}")
                subprocess.run(["say", "-v", "Samantha", clean], capture_output=True)

        asyncio.run(_speak())

    def transcribe(self, audio_path: str) -> str:
        """Transcribe audio."""
        result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=self.whisper_model)
        return result.get("text", "").strip()

    def _init_audio_stream(self):
        """Pre-initialize audio stream for instant recording."""
        if not hasattr(self, '_audio_stream_ready'):
            self._sample_rate = 16000
            self._audio_stream_ready = True
            # Warm up the audio system
            if AUDIO_AVAILABLE:
                try:
                    sd.query_devices()  # Initialize audio subsystem
                except:
                    pass

    def record_audio_with_silence(self, max_duration: float = 30.0, silence_threshold: float = 0.005,
                                     silence_duration: float = 3.0, sample_rate: int = 16000) -> str:
        """Record with automatic silence detection - starts INSTANTLY."""
        if not AUDIO_AVAILABLE:
            return input("\n[Type response]: ")

        # Audio stream should already be warm from _init_audio_stream
        audio_chunks = []
        chunk_size = int(0.05 * sample_rate)  # 50ms chunks for faster response
        silent_chunks = 0
        has_speech = False
        peak_volume = 0.0
        stream_ready = False

        def callback(indata, frames, time_info, status):
            nonlocal silent_chunks, has_speech, peak_volume, stream_ready
            stream_ready = True
            audio_chunks.append(indata.copy())

            volume = np.abs(indata).mean()
            peak_volume = max(peak_volume, volume)
            dynamic_threshold = max(silence_threshold, peak_volume * 0.15)

            if volume < dynamic_threshold:
                silent_chunks += 1
            else:
                silent_chunks = 0
                has_speech = True

        # Start stream immediately - no print delay
        stream = sd.InputStream(samplerate=sample_rate, channels=1, dtype=np.float32,
                               blocksize=chunk_size, callback=callback, latency='low')
        stream.start()

        print("🎤", end=" ", flush=True)  # Minimal indicator

        start_time = time.time()
        while True:
            time.sleep(0.05)  # Faster polling
            elapsed = time.time() - start_time

            if elapsed >= max_duration:
                print("(max time)")
                break
            if has_speech and silent_chunks >= int(silence_duration / 0.05):
                print("✓")
                break
            if not has_speech and elapsed > 8.0:
                print("(no response)")
                break

        stream.stop()
        stream.close()

        if not audio_chunks:
            return ""

        audio = np.concatenate(audio_chunks, axis=0)
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.9

        print("   Transcribing...", end=" ", flush=True)

        temp_path = tempfile.mktemp(suffix=".wav")
        with wave.open(temp_path, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes((audio * 32767).astype(np.int16).tobytes())

        text = self.transcribe(temp_path)
        os.unlink(temp_path)
        return text

    def check_red_flags(self, answer: str) -> list:
        """Check for red flags in answer and return follow-up questions."""
        answer_lower = answer.lower()
        followups = []

        for flag, questions in self.RED_FLAGS.items():
            if flag in answer_lower:
                self.red_flags_found.append(flag)
                followups.extend(questions)

        return followups[:4]  # Max 4 follow-ups per answer

    def save_exchange(self, category: str, question: str, answer: str, is_followup: bool = False):
        """Save to database with medication correction only for medication questions."""
        # Only do medication correction for medication-related questions
        if category == "medications" or "medication" in question.lower() or "medicine" in question.lower():
            corrected_answer = correct_medications_in_text(answer)
            meds_found = extract_medications(answer)
            if meds_found:
                med_names = [m["match"] for m in meds_found]
                print(f"   💊 Medications: {', '.join(med_names)}")
        else:
            corrected_answer = answer

        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''INSERT INTO exchanges (session_id, category, question, answer, timestamp, is_followup)
                     VALUES (?, ?, ?, ?, ?, ?)''',
                  (self.session_id, category, question, corrected_answer, datetime.now().isoformat(), 1 if is_followup else 0))
        conn.commit()
        conn.close()
        self.interview_data.append({"category": category, "q": question, "a": corrected_answer})

    def ask_question(self, question: str, category: str, is_followup: bool = False) -> str:
        """Ask a question and get response with compassion."""
        prefix = "   ↳ " if is_followup else "🩺 "
        print(f"\n{prefix}{question}", flush=True)

        # Use compassionate tone for sensitive topics
        sensitive = category in ["mental_health", "social_history", "suicidal"]
        self.speak(question, compassionate=sensitive)

        # Mic starts IMMEDIATELY after speech - no delay
        answer = self.record_audio_with_silence(max_duration=30.0, silence_duration=2.5)

        if answer and len(answer.strip()) > 1:
            print(f"👤 \"{answer}\"")

            # Brief acknowledgment so patient knows they were heard
            ack_phrases = ["Got it.", "Okay.", "I understand.", "Thank you.", "Alright."]
            ack = random.choice(ack_phrases)
            print(f"   ✓ {ack}")

            self.save_exchange(category, question, answer, is_followup)

            # Acknowledge sensitive answers with empathy
            if sensitive and any(word in answer.lower() for word in ["yes", "depressed", "anxious", "scared", "hurt", "suicide", "kill"]):
                empathy = "Thank you for sharing that with me. I appreciate your honesty."
                print(f"   💙 {empathy}")
                self.speak(empathy, compassionate=True)
            return answer
        else:
            print("   (no response - moving on)")
            return ""

    def start_session(self):
        """Start new session."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''INSERT INTO sessions (timestamp) VALUES (?)''', (datetime.now().isoformat(),))
        self.session_id = c.lastrowid
        conn.commit()
        conn.close()
        self.interview_data = []
        self.red_flags_found = []
        print(f"\n📋 Session #{self.session_id}")

    def run_interview(self):
        """Run comprehensive interview."""
        self.start_session()

        print("\n" + "-" * 60)
        greeting = "Hi there. I'm your triage nurse, and I'm here to help you today. I'm going to ask you some questions so we can take the best care of you. Take your time, and please be as open as you can. Everything you share stays confidential."
        print(f"🩺 {greeting}")
        self.speak(greeting, compassionate=True)
        time.sleep(1)

        # Get patient sex first for appropriate questions
        sex_question = "First, for our records, are you male or female?"
        print(f"\n🩺 {sex_question}")
        self.speak(sex_question)
        sex_answer = self.record_audio_with_silence(max_duration=10.0, silence_duration=2.0)
        if sex_answer:
            print(f"👤 {sex_answer}")
            self.save_exchange("demographics", sex_question, sex_answer)
            sex_lower = sex_answer.lower()
            # Handle common transcription errors and variations
            male_words = ["male", "mail", "man", "men", "boy", "guy", "dude", "him", "he"]
            female_words = ["female", "woman", "women", "girl", "lady", "her", "she", "fema"]

            is_female = any(w in sex_lower for w in female_words)
            is_male = any(w in sex_lower for w in male_words) and not is_female

            if is_male:
                self.patient_sex = "male"
            elif is_female:
                self.patient_sex = "female"
            print(f"   (Recorded: {self.patient_sex or 'not specified'})")

        # Go through each section
        for section_name, questions in self.TRIAGE_SECTIONS.items():
            section_display = section_name.replace("_", " ").title()
            print(f"\n{'─' * 40}")
            print(f"📝 {section_display}")
            print('─' * 40)

            # Skip women-specific questions for male patients
            if section_name == "women_specific":
                if self.patient_sex == "male":
                    print(f"\n   (Skipping pregnancy questions - patient is male)")
                    continue
                self.speak("I need to ask a couple of questions that apply to people who may become pregnant.", compassionate=True)
            elif section_name == "mental_health":
                transition = "I'm going to ask you a few questions about how you've been feeling emotionally. These can be sensitive, but they're really important for your care. There's no judgment here."
                print(f"\n   💙 {transition}")
                self.speak(transition, compassionate=True)
                time.sleep(0.5)
            elif section_name == "social_history":
                transition = "Now I need to ask about some personal habits. Please be honest - this information helps us give you safer care, and it's completely confidential."
                print(f"\n   💙 {transition}")
                self.speak(transition, compassionate=True)
                time.sleep(0.5)

            for question in questions:
                answer = self.ask_question(question, section_name)

                # Check for red flags and ask follow-ups
                if answer:
                    followups = self.check_red_flags(answer)
                    for fq in followups:
                        self.ask_question(fq, f"{section_name}_followup", is_followup=True)
                        time.sleep(0.3)

                time.sleep(0.5)

        # Closing
        closing = "Thank you so much for sharing all of that with me. I know some of those questions can be difficult. You did great. I'm now going to prepare your triage assessment, and someone from our team will be with you soon."
        print(f"\n🩺 {closing}")
        self.speak(closing, compassionate=True)

    def generate_report(self) -> str:
        """Generate comprehensive report."""
        print("\n⏳ Generating comprehensive triage report...")

        interview_text = ""
        current_category = ""
        for ex in self.interview_data:
            if ex['category'] != current_category:
                current_category = ex['category']
                interview_text += f"\n\n### {current_category.replace('_', ' ').upper()}\n"
            interview_text += f"Q: {ex['q']}\nA: {ex['a']}\n"

        if self.red_flags_found:
            interview_text += f"\n\n### RED FLAGS DETECTED DURING INTERVIEW\n"
            interview_text += ", ".join(set(self.red_flags_found))

        prompt = self.TRIAGE_PROMPT.format(
            interview_data=interview_text,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M")
        )

        report = self.triage_engine._generate(prompt, max_tokens=1200)

        # Save
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''UPDATE sessions SET status = 'completed' WHERE id = ?''', (self.session_id,))
        c.execute('''INSERT INTO reports (session_id, report, timestamp) VALUES (?, ?, ?)''',
                  (self.session_id, report, datetime.now().isoformat()))
        conn.commit()
        conn.close()

        return report

    def run(self):
        """Run complete triage."""
        try:
            self.run_interview()
            report = self.generate_report()

            print("\n" + "=" * 60)
            print("   TRIAGE ASSESSMENT REPORT")
            print("=" * 60)
            print(report)
            print("=" * 60)

            self.speak("Your triage assessment is complete. A member of the medical team will see you shortly.")

            # Save report
            report_file = f"triage_report_{self.session_id}.md"
            with open(report_file, "w") as f:
                f.write(report)
            print(f"\n📄 Saved: {report_file}")

            # Summary
            print(f"\n📊 Interview Summary:")
            print(f"   Questions asked: {len(self.interview_data)}")
            print(f"   Red flags found: {len(set(self.red_flags_found))}")
            if self.red_flags_found:
                print(f"   Flags: {', '.join(set(self.red_flags_found))}")

            return report

        except KeyboardInterrupt:
            print("\n\nSession ended.")
            return None


def main():
    import time

    print("\n" + "=" * 60)
    print("   VOICETRIAGE AI")
    print("   Comprehensive Emergency Triage System")
    print("=" * 60)

    if not AUDIO_AVAILABLE:
        print("\n⚠️  Installing microphone support...")
        subprocess.run(["pip", "install", "sounddevice"], capture_output=True)
        print("   Restart the application.")
        return

    app = ComprehensiveTriageAI()

    print("\n🚀 Starting comprehensive triage in 3 seconds...")
    print("   (Press Ctrl+C at any time to stop)")
    time.sleep(3)

    app.run()


if __name__ == "__main__":
    main()
