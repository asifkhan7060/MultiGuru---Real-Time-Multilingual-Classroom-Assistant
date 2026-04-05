import os
import sys
import traceback
from pathlib import Path

# Redirect stdout and stderr to a log file
log_file = open("test_xtts_full.log", "w", encoding="utf-8")
sys.stdout = log_file
sys.stderr = log_file

try:
    backend_voice_dir = Path(__file__).parent.parent / "backend" / "voice_samples"
    wav_files = list(backend_voice_dir.rglob("voice_sample.*"))
    if not wav_files:
        print("No voice sample found!")
        sys.exit(1)
    speaker_wav = str(wav_files[0])
    print(f"Testing with speaker sample: {speaker_wav}")

    os.environ["COQUI_TOS_AGREED"] = "1"
    
    import torch
    _original_load = torch.load
    def _unsafe_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _original_load(*args, **kwargs)
    torch.load = _unsafe_load
    
    from TTS.api import TTS

    print("Loading XTTS...")
    xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")

    print("Generating cloned audio...")
    xtts_model.tts_to_file(
        text="Hello, this is a cloned voice test.",
        speaker_wav=speaker_wav,
        language="en",
        file_path="test_output.wav"
    )
    print("Success: Generated test_output.wav!")
except Exception as e:
    print("Caught Exception!")
    traceback.print_exc()

log_file.close()
