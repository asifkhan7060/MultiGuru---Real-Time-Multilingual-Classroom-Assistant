"""
End-to-end test of XTTS voice cloning with Max.wav
"""
import os
import sys
import soundfile as sf
import torch
import torchaudio

# Fix stdout encoding for Windows
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Monkey-patch torchaudio BEFORE importing TTS
def _safe_torchaudio_load(filepath, *args, **kwargs):
    data, samplerate = sf.read(filepath)
    tensor = torch.from_numpy(data).float()
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    else:
        tensor = tensor.t()
    return tensor, samplerate
torchaudio.load = _safe_torchaudio_load

os.environ["COQUI_TOS_AGREED"] = "1"

from TTS.api import TTS

# Patch torch.load for XTTS compatibility
_original_load = torch.load
def _unsafe_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_load(*args, **kwargs)
torch.load = _unsafe_load

print("Loading XTTS v2 model...")
model = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
torch.load = _original_load  # restore

# Check voice sample
voice_sample = os.path.join(os.path.dirname(__file__), "..", "backend", "voice_samples", "voice_sample.wav")
print(f"Voice sample exists: {os.path.exists(voice_sample)}")

if os.path.exists(voice_sample):
    data, sr = sf.read(voice_sample)
    print(f"voice_sample.wav: sr={sr}, duration={len(data)/sr:.2f}s, shape={data.shape}")

# Convert to safe WAV (16kHz mono) — same as pipeline does
from pydub import AudioSegment
safe_wav = "test_safe_speaker.wav"
audio_seg = AudioSegment.from_file(voice_sample)
audio_seg = audio_seg.set_frame_rate(16000).set_channels(1).set_sample_width(2)
audio_seg.export(safe_wav, format="wav")

data_safe, sr_safe = sf.read(safe_wav)
print(f"Safe WAV: sr={sr_safe}, duration={len(data_safe)/sr_safe:.2f}s, shape={data_safe.shape}")

# XTTS recommends 6-12 seconds max for speaker reference
# Our file is 36 seconds — that's too long! Let's crop to 10 seconds.
cropped_wav = "test_cropped_speaker.wav"
audio_cropped = audio_seg[:10000]  # first 10 seconds
audio_cropped.export(cropped_wav, format="wav")
data_crop, sr_crop = sf.read(cropped_wav)
print(f"Cropped WAV (10s): sr={sr_crop}, duration={len(data_crop)/sr_crop:.2f}s")

# Test 1: Clone with FULL safe wav, Hindi
print("\n--- Test 1: Clone with full safe_wav, language='hi' ---")
try:
    model.tts_to_file(
        text="Namaste yeh ek test hai",
        speaker_wav=safe_wav,
        language="hi",
        file_path="clone_output_hi_full.wav"
    )
    if os.path.exists("clone_output_hi_full.wav"):
        out_data, out_sr = sf.read("clone_output_hi_full.wav")
        print(f"OK Hindi clone (full): sr={out_sr}, duration={len(out_data)/out_sr:.2f}s")
except Exception as e:
    print(f"FAIL Hindi clone (full): {e}")

# Test 2: Clone with CROPPED wav, Hindi
print("\n--- Test 2: Clone with cropped_wav (10s), language='hi' ---")
try:
    model.tts_to_file(
        text="Namaste yeh ek test hai",
        speaker_wav=cropped_wav,
        language="hi",
        file_path="clone_output_hi_cropped.wav"
    )
    if os.path.exists("clone_output_hi_cropped.wav"):
        out_data, out_sr = sf.read("clone_output_hi_cropped.wav")
        print(f"OK Hindi clone (cropped): sr={out_sr}, duration={len(out_data)/out_sr:.2f}s")
except Exception as e:
    print(f"FAIL Hindi clone (cropped): {e}")

# Test 3: Clone with ORIGINAL file directly (48kHz), English
print("\n--- Test 3: Clone with ORIGINAL voice_sample.wav (48kHz), language='en' ---")
try:
    model.tts_to_file(
        text="Hello this is a test of voice cloning",
        speaker_wav=voice_sample,
        language="en",
        file_path="clone_output_en_original.wav"
    )
    if os.path.exists("clone_output_en_original.wav"):
        out_data, out_sr = sf.read("clone_output_en_original.wav")
        print(f"OK English clone (original): sr={out_sr}, duration={len(out_data)/out_sr:.2f}s")
except Exception as e:
    print(f"FAIL English clone (original): {e}")

# Test 4: Clone with CROPPED wav, English
print("\n--- Test 4: Clone with cropped_wav (10s), language='en' ---")
try:
    model.tts_to_file(
        text="Hello this is a test of voice cloning",
        speaker_wav=cropped_wav,
        language="en",
        file_path="clone_output_en_cropped.wav"
    )
    if os.path.exists("clone_output_en_cropped.wav"):
        out_data, out_sr = sf.read("clone_output_en_cropped.wav")
        print(f"OK English clone (cropped): sr={out_sr}, duration={len(out_data)/out_sr:.2f}s")
except Exception as e:
    print(f"FAIL English clone (cropped): {e}")

# Cleanup temp files
for f in [safe_wav, cropped_wav]:
    if os.path.exists(f):
        os.unlink(f)

print("\nDONE. Check clone_output_*.wav files to compare voice quality.")
