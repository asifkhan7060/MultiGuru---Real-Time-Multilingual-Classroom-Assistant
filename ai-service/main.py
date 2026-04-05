"""
VidyaSetu MultiGuru — AI Service
Real-time Speech-to-Text → Translation → Text-to-Speech pipeline
Models: Faster-Whisper (GPU) + NLLB-200 + Edge-TTS (multilingual neural voices)
"""

import os
import re
import base64
import tempfile
import logging
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from faster_whisper import WhisperModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import edge_tts
from pydub import AudioSegment
import torch
import os
import soundfile as sf
os.environ["COQUI_TOS_AGREED"] = "1"

# Monkey-patch torchaudio to bypass FFmpeg / torchcodec dependencies on Windows
import torchaudio
def _safe_torchaudio_load(filepath, *args, **kwargs):
    data, samplerate = sf.read(filepath)
    tensor = torch.from_numpy(data).float()
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    else:
        tensor = tensor.t()
    return tensor, samplerate
torchaudio.load = _safe_torchaudio_load

try:
    from TTS.api import TTS
except ImportError:
    TTS = None


# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("multiguru-ai")

# ─────────────────────────────────────────────
# Global model references (loaded once at startup)
# ─────────────────────────────────────────────
whisper_model = None
translation_model = None
tokenizer = None
xtts_model = None
models_ready = False
DEVICE = "cpu"  # Auto-detected at startup

# ─────────────────────────────────────────────
# NLLB language code mapping
# ─────────────────────────────────────────────
NLLB_LANG_CODES = {
    "hindi": "hin_Deva",
    "tamil": "tam_Taml",
    "telugu": "tel_Telu",
    "bengali": "ben_Beng",
    "marathi": "mar_Deva",
    "gujarati": "guj_Gujr",
    "kannada": "kan_Knda",
    "malayalam": "mal_Mlym",
    "punjabi": "pan_Guru",
    "urdu": "urd_Arab",
    "french": "fra_Latn",
    "spanish": "spa_Latn",
    "german": "deu_Latn",
}

# ─────────────────────────────────────────────
# Edge-TTS voice mapping (high-quality neural voices)
# ─────────────────────────────────────────────
EDGE_TTS_VOICES = {
    "hindi": "hi-IN-SwaraNeural",
    "tamil": "ta-IN-PallaviNeural",
    "telugu": "te-IN-ShrutiNeural",
    "bengali": "bn-IN-TanishaaNeural",
    "marathi": "mr-IN-AarohiNeural",
    "gujarati": "gu-IN-DhwaniNeural",
    "kannada": "kn-IN-SapnaNeural",
    "malayalam": "ml-IN-SobhanaNeural",
    "punjabi": "hi-IN-SwaraNeural",  # No pa-IN voice in Edge-TTS; using Hindi (closest available)
    "urdu": "ur-IN-GulNeural",
    "french": "fr-FR-DeniseNeural",
    "spanish": "es-ES-ElviraNeural",
    "german": "de-DE-KatjaNeural",
}

# ─────────────────────────────────────────────
# XTTS Voice Clone mapping
# ─────────────────────────────────────────────
XTTS_LANG_CODES = {
    "hindi": "hi",
    "french": "fr",
    "spanish": "es",
    "german": "de",
    "english": "en",
    # Hindi is currently the only guaranteed Indian language natively supported in XTTS v2 multi-dataset.
}


def detect_device():
    """Auto-detect CUDA availability."""
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"🎮 CUDA available — using GPU: {gpu_name}")
        return "cuda"
    else:
        logger.warning("⚠️ CUDA not available — falling back to CPU (slower)")
        return "cpu"


def load_models():
    """Load Whisper and NLLB models into GPU/CPU memory once."""
    global whisper_model, translation_model, tokenizer, models_ready, DEVICE

    DEVICE = detect_device()
    # User strategy requires WhisperModel("medium", compute_type="float16") explicitly. 
    # Fallback applied dynamically by ctranslate2 if float16 not supported natively on system CPUs.
    compute_type = "float16"

    logger.info(f"⏳ Loading Whisper model (medium, {DEVICE}, {compute_type})...")
    whisper_model = WhisperModel("medium", device=DEVICE, compute_type=compute_type)
    logger.info("✅ Whisper loaded")

    logger.info("⏳ Loading NLLB-200 translation model...")
    model_name = "facebook/nllb-200-distilled-600M"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    translation_model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name, 
        use_safetensors=True,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
    ).to(DEVICE)
    logger.info("✅ NLLB-200 loaded")

    logger.info("✅ Edge-TTS ready (no model download needed — neural voices via API)")

    global xtts_model
    if TTS is not None:
        try:
            logger.info("⏳ Loading XTTS v2 model for Voice Cloning... (This might take a moment to download upon first run)")
            
            # Permanent torch.load patch — XTTS needs weights_only=False both for
            # model loading AND during inference (speaker embedding extraction).
            _original_load = torch.load
            def _unsafe_load(*args, **kwargs):
                kwargs["weights_only"] = False
                return _original_load(*args, **kwargs)
            torch.load = _unsafe_load
            
            xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(DEVICE)
            # NOTE: Do NOT restore torch.load — XTTS needs the patch during tts_to_file() too
            
            logger.info("✅ XTTS v2 loaded")
        except Exception as e:
            logger.error(f"❌ Failed to load XTTS v2: {e}")
            xtts_model = None
    else:
        logger.warning("📦 TTS package not found. Voice Cloning will be unavailable.")

    models_ready = True
    logger.info(f"🚀 All models ready on {DEVICE.upper()}!")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, cleanup on shutdown."""
    load_models()
    yield
    logger.info("Shutting down AI service...")


# ─────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────
app = FastAPI(
    title="VidyaSetu MultiGuru AI Service",
    description="Real-time speech translation pipeline",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────
class AudioInput(BaseModel):
    audio_base64: str
    source_language: str = "en"
    target_language: str = "hindi"
    vad_threshold: float = 0.35  # Voice detection sensitivity (0.1=very sensitive, 0.9=very strict)
    voice_mode: str = "fast"  # "fast" = Edge-TTS, "clone" = XTTS voice cloning (future)


class TranslationResult(BaseModel):
    original_text: str
    translated_text: str
    audio_base64: str


# ─────────────────────────────────────────────
# Helper: convert browser WebM/Opus → WAV
# ─────────────────────────────────────────────
def convert_to_wav(input_path: str, output_path: str):
    """Convert any audio format to 16kHz mono WAV using pydub (ffmpeg)."""
    try:
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        audio.export(output_path, format="wav")
    except Exception as e:
        logger.error(f"Audio conversion failed: {e}")
        raise HTTPException(status_code=400, detail=f"Audio conversion failed: {str(e)}")


# ─────────────────────────────────────────────
# Edge-TTS: Generate speech in target language
# ─────────────────────────────────────────────
async def generate_tts_audio(text: str, target_language: str, output_path: str):
    """Generate speech audio using Edge-TTS neural voices with fallback."""
    voice = EDGE_TTS_VOICES.get(target_language, "hi-IN-SwaraNeural")
    logger.info(f"🔊 Generating TTS with voice: {voice} for language: {target_language}")

    try:
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_path)
        logger.info(f"✅ TTS audio saved: {output_path}")
    except Exception as e:
        logger.warning(f"⚠️ Edge-TTS failed with voice '{voice}': {e}")
        # Fallback: try Hindi voice as universal fallback
        if voice != "hi-IN-SwaraNeural":
            logger.info(f"🔄 Retrying TTS with fallback voice: hi-IN-SwaraNeural")
            try:
                communicate = edge_tts.Communicate(text, "hi-IN-SwaraNeural")
                await communicate.save(output_path)
                logger.info(f"✅ TTS fallback succeeded")
                return
            except Exception as e2:
                logger.error(f"❌ TTS fallback also failed: {e2}")
        # Don't crash the pipeline — return without audio
        logger.error(f"❌ TTS generation failed completely for '{target_language}'")


# ─────────────────────────────────────────────
# XTTS: Generate cloned speech using voice sample
# ─────────────────────────────────────────────
def _prepare_speaker_wav(source_path: str) -> str:
    """
    Prepare a speaker WAV file optimized for XTTS v2 voice cloning.
    - Converts to 22050Hz mono WAV (XTTS native sample rate — NOT 16kHz!)
    - Trims to first 10 seconds (XTTS works best with 6-12s reference clips)
    Returns path to a temp WAV file (caller must clean up).
    """
    safe_wav = tempfile.mktemp(suffix="_speaker.wav")
    try:
        audio = AudioSegment.from_file(source_path)
        # Trim to first 10 seconds for optimal XTTS voice embedding
        if len(audio) > 10000:
            audio = audio[:10000]
            logger.info(f"✂️ Trimmed speaker sample to 10s (original: {len(AudioSegment.from_file(source_path))/1000:.1f}s)")
        # XTTS v2 native sample rate is 22050Hz — using 16kHz destroys the voice signature!
        audio = audio.set_frame_rate(22050).set_channels(1).set_sample_width(2)
        audio.export(safe_wav, format="wav")
        logger.info(f"✅ Speaker WAV prepared: 22050Hz mono, {os.path.getsize(safe_wav)//1024}KB")
        return safe_wav
    except Exception as e:
        if os.path.exists(safe_wav):
            os.unlink(safe_wav)
        raise RuntimeError(f"Speaker WAV preparation failed: {e}")


async def generate_clone_audio(text: str, target_language: str, output_path: str) -> bool:
    """Generate speech audio matching user's voice leveraging XTTS v2."""
    xtts_lang = XTTS_LANG_CODES.get(target_language)
    
    if not xtts_model:
        logger.warning("⚠️ XTTS model not loaded. Falling back to Fast Mode.")
        return False
        
    if not xtts_lang:
        logger.warning(f"⚠️ Language '{target_language}' unsupported by XTTS. Falling back to Fast Mode.")
        return False
        
    backend_voice_dir = Path(__file__).parent.parent / "backend" / "voice_samples"
    wav_files = list(backend_voice_dir.rglob("voice_sample.*"))
    if not wav_files:
        logger.warning("⚠️ No voice sample found in backend directory. Falling back to Fast Mode.")
        return False
        
    original_speaker_wav = str(wav_files[0])
    logger.info(f"🎙️ Using XTTS for Voice Cloning. Language: {xtts_lang}, Voice Sample: {original_speaker_wav}")
    
    # Prepare speaker WAV at correct sample rate and duration for XTTS
    safe_wav = None
    try:
        safe_wav = _prepare_speaker_wav(original_speaker_wav)
    except Exception as e:
        logger.error(f"❌ Could not prepare voice sample: {e}")
        return False

    try:
        await asyncio.to_thread(
            xtts_model.tts_to_file,
            text=text,
            speaker_wav=safe_wav,
            language=xtts_lang,
            file_path=output_path
        )
        logger.info(f"✅ XTTS clone audio saved: {output_path}")
        return True
    except Exception as e:
        logger.error(f"❌ XTTS Voice Cloning exception: {e}")
        return False
    finally:
        if safe_wav and os.path.exists(safe_wav):
            try:
                os.unlink(safe_wav)
            except OSError:
                pass


# ─────────────────────────────────────────────
# Whisper hallucination detection & quality filters
# ─────────────────────────────────────────────
# Common Whisper hallucination patterns when processing noise/silence
HALLUCINATION_PATTERNS = [
    r"^(thank you|thanks|bye|goodbye|see you|subscribe|like and subscribe)\.?$",
    r"^(you|he|she|it|the|a|an|is|was|are|were|ok|okay|please|yes|no)\.?$",
    r"^\W*$",  # Only punctuation/whitespace
    r"^(.{1,3})$",  # Very short (1-3 chars)
    r"(.+?)\1{2,}",  # Repeated phrase 3+ times (e.g., "the the the")
    r"^♪.*$",  # Music note (Whisper outputs this for music)
    r"^\[.*\]$",  # Bracketed text like [Music], [Applause]
    r"^\(.*\)$",  # Parenthesized text
]

def is_hallucination(text: str) -> bool:
    """Detect if Whisper output is likely a hallucination."""
    cleaned = text.strip().lower()

    # Empty or too short to be real speech
    if len(cleaned) < 4:
        return True

    # Check against known hallucination patterns
    for pattern in HALLUCINATION_PATTERNS:
        if re.match(pattern, cleaned, re.IGNORECASE):
            logger.info(f"🔇 Filtered hallucination: '{text}' (pattern: {pattern})")
            return True

    # Check for excessive repetition (word-level)
    words = cleaned.split()
    if len(words) >= 3:
        unique_words = set(words)
        # If 70%+ of words are the same word, it's repetitive hallucination
        if len(unique_words) <= max(1, len(words) * 0.3):
            logger.info(f"🔇 Filtered repetitive hallucination: '{text}'")
            return True

    return False


def filter_low_confidence_segments(segments_list: list, min_no_speech_threshold: float = 0.85) -> list:
    """
    Filter out Whisper segments with very high no-speech probability.
    Relaxed threshold (0.85) — only drop when Whisper is very confident there's no speech.
    avg_logprob filtering removed to avoid dropping valid but uncertain speech.
    """
    filtered = []
    for seg in segments_list:
        # Drop segments where Whisper is very confident there's no speech
        if hasattr(seg, 'no_speech_prob') and seg.no_speech_prob > min_no_speech_threshold:
            logger.info(f"🔇 Dropped no-speech segment (no_speech={seg.no_speech_prob:.2f}): '{seg.text}'")
            continue
        filtered.append(seg)
    return filtered


def clean_translation_text(text: str) -> str:
    """
    Post-process translation output to remove common NLLB artifacts.
    """
    if not text:
        return text
    # Remove common NLLB artifacts
    cleaned = text.strip()
    # Remove stray "done" tokens that NLLB sometimes appends
    cleaned = re.sub(r'\bdone\b', '', cleaned, flags=re.IGNORECASE).strip()
    # Remove repeated punctuation (e.g., "...,,,")
    cleaned = re.sub(r'([,\.!?;:]){2,}', r'\1', cleaned)
    # Remove leading/trailing punctuation artifacts
    cleaned = cleaned.strip(' ,;:')
    # Collapse multiple spaces
    cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
    return cleaned if cleaned else text


# ─────────────────────────────────────────────
# Core pipeline: STT + Translation (sync, runs in thread pool)
# ─────────────────────────────────────────────
def stt_and_translate(audio_bytes: bytes, target_language: str, vad_threshold: float = 0.35) -> dict:
    """
    Steps 1-4: Decode → STT → Translate
    Returns dict with original_text, translated_text, and temp file paths.
    """
    temp_input = None
    temp_wav = None

    try:
        # 1. Save raw audio chunk to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as f:
            f.write(audio_bytes)
            temp_input = f.name

        # 2. Convert to WAV for Whisper
        temp_wav = temp_input + ".wav"
        convert_to_wav(temp_input, temp_wav)

        # 3. Speech → Text (Whisper) — VAD disabled for better accuracy with buffered chunks
        logger.info("🎤 Running Whisper STT (medium model, no VAD)...")
        segments, info = whisper_model.transcribe(
            temp_wav,
            beam_size=1,  # Greedy search: significantly faster than beam=5
            language="en",
            vad_filter=False,
        )

        # Collect segments and apply confidence filtering
        segments_list = list(segments)
        segments_list = filter_low_confidence_segments(segments_list)

        original_text = " ".join([seg.text for seg in segments_list]).strip()

        if not original_text:
            # Silently skip no speech
            return {"original_text": "", "translated_text": "", "temp_files": [temp_input, temp_wav]}

        # 3b. Hallucination detection — filter out Whisper's common noise artifacts
        if is_hallucination(original_text):
            return {"original_text": "", "translated_text": "", "temp_files": [temp_input, temp_wav]}

        logger.info(f"📝 Recognized: {original_text}")

        # 4. Translate (NLLB-200)
        target_code = NLLB_LANG_CODES.get(target_language, "hin_Deva")
        logger.info(f"🌍 Translating to {target_language} ({target_code})...")

        inputs = tokenizer(original_text, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        translated_tokens = translation_model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_code),
            max_new_tokens=256,
            num_beams=1,  # Greedy search instead of standard 4-5 beams
            do_sample=False,
        )
        translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)

        # Clean translation output (remove NLLB artifacts)
        translated_text = clean_translation_text(translated_text)
        logger.info(f"🌐 Translated: {translated_text}")

        return {
            "original_text": original_text,
            "translated_text": translated_text,
            "temp_files": [temp_input, temp_wav],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"STT/Translation error: {e}")
        # Return fallback text cleanly to frontend without HTTP 500 to keep stream alive
        return {
            "original_text": "",
            "translated_text": "[Audio unclear, retrying...]",
            "temp_files": []
        }


# ─────────────────────────────────────────────
# Full async pipeline: STT + Translate + TTS
# ─────────────────────────────────────────────
async def process_full_pipeline(audio_bytes: bytes, target_language: str, vad_threshold: float = 0.35, voice_mode: str = "fast") -> dict:
    """
    Full pipeline: STT (thread) → Translate (thread) → TTS (Edge-TTS or XTTS)
    """
    temp_output = None

    try:
        # Run STT + Translation in thread pool (GPU ops, avoid blocking event loop)
        result = await asyncio.to_thread(stt_and_translate, audio_bytes, target_language, vad_threshold)

        temp_files = result.get("temp_files", [])

        if not result["translated_text"]:
            # No speech detected — cleanup and return empty
            for path in temp_files:
                if path and os.path.exists(path):
                    try: os.unlink(path)
                    except OSError: pass
            return {"original_text": "", "translated_text": "", "audio_base64": ""}

        # 5. Text → Speech (Edge-TTS or XTTS based on voice_mode)
        temp_output = tempfile.mktemp(suffix=".wav" if voice_mode == "clone" else ".mp3")
        
        tts_success = False
        if voice_mode == "clone":
            tts_success = await generate_clone_audio(result["translated_text"], target_language, temp_output)
            
        # Fallback to Edge-TTS if clone failed or voice_mode is fast
        if not tts_success:
            await generate_tts_audio(result["translated_text"], target_language, temp_output)

        # 6. Encode output audio to base64
        audio_out_b64 = ""
        if os.path.exists(temp_output) and os.path.getsize(temp_output) > 0:
            with open(temp_output, "rb") as f:
                audio_out_b64 = base64.b64encode(f.read()).decode("utf-8")
            logger.info(f"📦 TTS audio size: {len(audio_out_b64) // 1024}KB base64")
        else:
            logger.warning("⚠️ TTS produced empty audio file")

        return {
            "original_text": result["original_text"],
            "translated_text": result["translated_text"],
            "audio_base64": audio_out_b64,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

    finally:
        # Cleanup all temp files
        all_temps = result.get("temp_files", []) if 'result' in dir() else []
        if temp_output:
            all_temps.append(temp_output)
        for path in all_temps:
            if path and os.path.exists(path):
                try: os.unlink(path)
                except OSError: pass


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────
@app.get("/health")
async def health_check():
    """Check if all models are loaded and ready."""
    return {
        "status": "ready" if models_ready else "loading",
        "models": {
            "whisper": whisper_model is not None,
            "nllb": translation_model is not None,
            "tts": "edge-tts (neural)",
            "xtts_clone": xtts_model is not None,
        },
    }


@app.post("/process-audio", response_model=TranslationResult)
async def process_audio(data: AudioInput):
    """
    Process an audio chunk through the full pipeline:
    Speech-to-Text → Translation → Text-to-Speech
    """
    if not models_ready:
        raise HTTPException(status_code=503, detail="Models still loading, please wait...")

    # Decode base64 audio
    try:
        audio_bytes = base64.b64decode(data.audio_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 audio data")

    if len(audio_bytes) < 100:
        return TranslationResult(original_text="", translated_text="", audio_base64="")

    try:
        # Run full async pipeline
        result = await process_full_pipeline(
            audio_bytes, 
            data.target_language, 
            data.vad_threshold,
            data.voice_mode
        )
        return TranslationResult(**result)
    except Exception as e:
        logger.error("Pipeline failure in endpoint. Sending recovery text.")
        return TranslationResult(original_text="", translated_text="[Audio unclear, retrying...]", audio_base64="")


@app.get("/languages")
async def get_languages():
    """Return supported target languages."""
    return {
        "source": ["en"],
        "targets": list(NLLB_LANG_CODES.keys()),
    }


# ─────────────────────────────────────────────
# Run with: uvicorn main:app --host 0.0.0.0 --port 8000
# ─────────────────────────────────────────────