"""
MedASR-based medical speech transcription.
"""
import torch
import librosa
import numpy as np
from transformers import AutoModelForCTC, AutoProcessor


class MedicalTranscriber:
    """MedASR-based medical speech transcription."""

    def __init__(self, device: str = None):
        """
        Initialize MedASR transcriber.

        Args:
            device: 'cuda', 'mps', 'cpu', or None for auto-detect
        """
        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.model_id = "google/medasr"

        print(f"Loading MedASR on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForCTC.from_pretrained(self.model_id).to(self.device)
        self.model.eval()
        print("MedASR loaded successfully")

    def transcribe(self, audio_path: str) -> str:
        """
        Transcribe audio file to text.

        Args:
            audio_path: Path to audio file

        Returns:
            Transcribed text
        """
        # Load and resample to 16kHz
        speech, sr = librosa.load(audio_path, sr=16000)
        return self._transcribe_array(speech)

    def transcribe_array(self, audio_array: np.ndarray, sample_rate: int = 16000) -> str:
        """
        Transcribe audio array directly.

        Args:
            audio_array: Audio samples as numpy array
            sample_rate: Sample rate of audio

        Returns:
            Transcribed text
        """
        # Resample if needed
        if sample_rate != 16000:
            audio_array = librosa.resample(
                audio_array,
                orig_sr=sample_rate,
                target_sr=16000
            )

        return self._transcribe_array(audio_array)

    def _transcribe_array(self, audio_array: np.ndarray) -> str:
        """Internal transcription method."""
        # Process audio
        inputs = self.processor(
            audio_array,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        # Generate
        with torch.no_grad():
            logits = self.model(**inputs).logits
            predicted_ids = torch.argmax(logits, dim=-1)

        # Decode
        transcription = self.processor.batch_decode(predicted_ids)[0]
        return transcription


if __name__ == "__main__":
    # Quick test
    import huggingface_hub

    transcriber = MedicalTranscriber()

    # Download and test with sample audio
    test_audio = huggingface_hub.hf_hub_download('google/medasr', 'test_audio.wav')
    result = transcriber.transcribe(test_audio)
    print(f"\nTest transcription: {result}")
