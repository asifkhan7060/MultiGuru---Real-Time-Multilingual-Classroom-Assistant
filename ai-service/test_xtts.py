import os
import sys
from pathlib import Path

# Setup paths
backend_voice_dir = Path(__file__).parent.parent / "backend" / "voice_samples"
wav_files = list(backend_voice_dir.rglob("voice_sample.*"))
if not wav_files:
    print("No voice sample found!")
    sys.exit(1)
speaker_wav = str(wav_files[0])
print(f"Testing with speaker sample: {speaker_wav}")

os.environ["COQUI_TOS_AGREED"] = "1"
from TTS.api import TTS

print("Loading XTTS...")
xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")

print("Generating cloned audio...")
try:
    xtts_model.tts_to_file(
        text="Hello, this is a cloned voice test.",
        speaker_wav=speaker_wav,
        language="en",
        file_path="test_output.wav"
    )
    print("Success: Generated test_output.wav!")
except Exception as e:
    print(f"Failed: {e}")
