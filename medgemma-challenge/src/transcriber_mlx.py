"""
Speech transcription using MLX Whisper for Apple Silicon.
"""
import mlx_whisper
import numpy as np
from typing import Union
import os


class TranscriberMLX:
    """MLX Whisper-based speech transcription optimized for Apple Silicon."""

    def __init__(self, model_size: str = "large-v3"):
        """
        Initialize Whisper transcriber.

        Args:
            model_size: Whisper model size (tiny, base, small, medium, large-v3)
        """
        self.model_size = model_size
        print(f"TranscriberMLX initialized with model: {model_size}")
        print("Model will download on first use")

    def transcribe(self, audio_path: str) -> str:
        """
        Transcribe audio file to text.

        Args:
            audio_path: Path to audio file

        Returns:
            Transcribed text
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        result = mlx_whisper.transcribe(
            audio_path,
            path_or_hf_repo=f"mlx-community/whisper-{self.model_size}-mlx"
        )

        return result["text"].strip()

    def transcribe_array(self, audio_array: np.ndarray, sample_rate: int = 16000) -> str:
        """
        Transcribe audio array directly.

        Args:
            audio_array: Audio samples as numpy array
            sample_rate: Sample rate of audio

        Returns:
            Transcribed text
        """
        import tempfile
        import soundfile as sf

        # Save to temp file (mlx_whisper requires file path)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name
            sf.write(temp_path, audio_array, sample_rate)

        try:
            result = self.transcribe(temp_path)
        finally:
            os.unlink(temp_path)

        return result


if __name__ == "__main__":
    # Quick test with sample audio
    transcriber = TranscriberMLX(model_size="base")

    # Create a simple test - we'll record actual audio later
    print("\nTranscriberMLX ready for testing!")
    print("Use: transcriber.transcribe('path/to/audio.wav')")
