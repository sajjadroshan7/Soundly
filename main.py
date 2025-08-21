# main.py
import os
from persian import record_farsi_audio, transcribe_farsi, clean_farsi_text, OUTPUT_FILE
from validation import compare_speakers
from api import extract

USER_VOICE = "user_voice.wav"
TEMP_VOICE = "temp_voice.wav"
MODEL_ID = "google/flan-t5-base"   # Can be changed

def main():
    # Step 1: If reference voice does not exist → record and save
    if not os.path.exists(USER_VOICE):
        print("🔹 Reference voice file not found. Recording a sample for reference...")
        record_farsi_audio(filename=USER_VOICE, duration=10)
        print(f"✅ Reference file saved as: {USER_VOICE}")
        return

    # Step 2: Record a new voice
    print("🎙️ Please say a new sentence...")
    record_farsi_audio(filename=TEMP_VOICE, duration=10)

    # Step 3: Compare speakers
    from speechbrain.inference import SpeakerRecognition
    verification = SpeakerRecognition.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
    score, prediction = verification.verify_files(USER_VOICE, TEMP_VOICE)

    print("\n--- Speaker Validation ---")
    print("Similarity score:", score.item())
    print("Same speaker?", "✅ Yes" if prediction else "❌ No")

    if not prediction:
        print("❌ User not recognized. Exiting.")
        return

    # Step 4: Transcribe to text
    raw_text = transcribe_farsi(TEMP_VOICE)
    cleaned_text = clean_farsi_text(raw_text)
    print("\n📝 Transcribed text:", cleaned_text)

    # Step 5: Interpret text with LLM + RegEx
    result = extract(cleaned_text, MODEL_ID)
    print("\n📦 Final result (JSON):")
    print(result.to_json())


if __name__ == "__main__":
    main()
