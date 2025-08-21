import sounddevice as sd
from scipy.io.wavfile import write
import whisper
from speechbrain.inference import SpeakerRecognition   # ✅ updated (instead of deprecated pretrained)
import torchaudio
import os

# ---------- Compare Speakers using SpeechBrain ----------
def compare_speakers(file1, file2):
    """
    Compares two audio files to check if the speakers are the same person.
    Uses SpeechBrain pretrained ECAPA-TDNN model.
    """
    verification = SpeakerRecognition.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
    score, prediction = verification.verify_files(file1, file2)

    print("\n--- Speaker Comparison ---")
    print("Similarity score:", score.item())
    print("Same speaker?", "✅ Yes" if prediction else "❌ No")

