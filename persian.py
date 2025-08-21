import whisper
import sounddevice as sd
from scipy.io.wavfile import write
import re
import os
current_dir = os.getcwd()
ffmpeg_path = os.path.join(current_dir,"ffmpeg", "bin")
os.environ["PATH"] += os.pathsep + ffmpeg_path
print("FFmpeg Path:", ffmpeg_path)
# ---------- Config ----------
SAMPLE_RATE = 16000
DURATION = 20  # seconds
OUTPUT_FILE = "voice_farsi.wav"

# ---------- Record Audio ----------
def record_farsi_audio(filename=OUTPUT_FILE, duration=DURATION, samplerate=SAMPLE_RATE):
    print(f"🎙️ Recording {duration} seconds of audio...")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
    sd.wait()
    write(filename, samplerate, audio)
    print(f"✅ Audio saved as: {filename}")

# ---------- Transcribe with Whisper ----------
def transcribe_farsi(file_path, model_size="large"):
    """
    Convert Persian audio to text using Whisper (offline)
    """
    model = whisper.load_model(model_size)
    result = model.transcribe(file_path, language="fa")
    return result["text"]

# ---------- Simple Cleaner ----------
def clean_farsi_text(text):
    """
    Basic cleaning of Persian text without Hazm
    - Remove extra spaces
    - Fix common issues
    """
    # Remove multiple spaces
    text = re.sub(r"\s+", " ", text)

    # Replace weird characters if exist
    replacements = {
        "ي": "ی",
        "ك": "ک",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    return text.strip()

# ---------- Main ----------
if __name__ == "__main__":
    record_farsi_audio()

    raw_text = transcribe_farsi(OUTPUT_FILE)
    print("\n📝 Raw Transcribed Text:", raw_text)

    improved_text = clean_farsi_text(raw_text)
    print("\n✅ Cleaned Text:", improved_text)
