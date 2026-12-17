"""Optional text-to-speech synthesis (Kokoro-82M) for the advanced panel.

Kokoro is an 82M-parameter TTS model (``hexgrad/Kokoro-82M`` on Hugging
Face) wrapped by the ``kokoro`` package; ``misaki`` converts text to
phonemes and a single shared ``KModel`` renders the audio.  The heavy
imports are optional: when the extra is not installed (see
requirements-tts.txt / scripts/install_tts.py) the app still runs and the
TTS endpoints report ``available: false`` instead of crashing at import.

Voice names follow ``{lang}{gender}_{name}`` (e.g. ``af_heart``) where the
first character is kokoro's language code (``kokoro.pipeline.LANG_CODES``).
The first synthesis downloads the model weights (~330 MB) and the requested
voice pack (~25 MB) from Hugging Face; English additionally needs the
spaCy ``en_core_web_sm`` model, which misaki downloads on first use.

Japanese voices ('j') are deliberately not offered: ``misaki[ja]`` needs
pyopenjtalk, which has no Python 3.14 wheels for macOS arm64.
"""

from __future__ import annotations

import io
import threading
import wave
from typing import Any

import numpy as np

#: Hugging Face repo holding the model weights and the voice packs.
REPO_ID = "hexgrad/Kokoro-82M"

#: Kokoro's output sample rate (Hz).
SAMPLE_RATE = 24000

#: Default voice (American English, female "heart").
DEFAULT_VOICE = "af_heart"

#: Gap inserted between synthesis chunks (sentence splits) so multi-paragraph
#: input does not read as one run-on block.
CHUNK_GAP_S = 0.15

#: Language dropdown: kokoro language code -> UI label.  Codes are kokoro's
#: own (``kokoro.pipeline.LANG_CODES``); 'j' (Japanese) is intentionally
#: absent — see the module docstring.
LANGUAGES: list[tuple[str, str]] = [
    ("a", "English (US)"),
    ("b", "English (GB)"),
    ("e", "Spanish"),
    ("f", "French"),
    ("h", "Hindi"),
    ("i", "Italian"),
    ("p", "Portuguese (BR)"),
    ("z", "Chinese (Mandarin)"),
]

#: Voice names per language code (hexgrad/Kokoro-82M ``voices/*.pt``).
VOICES: dict[str, list[str]] = {
    "a": [
        "af_alloy",
        "af_aoede",
        "af_bella",
        "af_heart",
        "af_jessica",
        "af_kore",
        "af_nicole",
        "af_nova",
        "af_river",
        "af_sarah",
        "af_sky",
        "am_adam",
        "am_echo",
        "am_eric",
        "am_fenrir",
        "am_liam",
        "am_michael",
        "am_onyx",
        "am_puck",
        "am_santa",
    ],
    "b": ["bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_george", "bm_lewis"],
    "e": ["ef_dora", "em_alex", "em_santa"],
    "f": ["ff_siwis"],
    "h": ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"],
    "i": ["if_sara", "im_nicola"],
    "p": ["pf_dora", "pm_alex", "pm_santa"],
    "z": [
        "zf_xiaobei",
        "zf_xiaoni",
        "zf_xiaoxiao",
        "zf_xiaoyi",
        "zm_yunjian",
        "zm_yunxi",
        "zm_yunxia",
        "zm_yunyang",
    ],
}

#: Every voice name across all languages (validation + fast lookup).
ALL_VOICES: set[str] = {v for names in VOICES.values() for v in names}

#: False until the kokoro/misaki extra is installed (see install_tts.py).
TTS_AVAILABLE = False
#: Import error message when TTS_AVAILABLE is False (for the UI hint).
TTS_IMPORT_ERROR = ""

try:
    import torch
    from kokoro import KModel, KPipeline

    TTS_AVAILABLE = True
except Exception as exc:  # noqa: BLE001 - any import failure = extra missing
    TTS_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

_lock = threading.RLock()
# Any, not object: the cached KPipeline/KModel instances are only callable
# when the optional kokoro extra is installed, and mypy must not flag the
# guarded call sites as "object not callable".
_pipelines: dict[str, Any] = {}
_shared_model: Any = None


class TTSUnavailableError(RuntimeError):
    """Raised when synthesis is requested without the optional extra."""


def _get_model() -> Any:
    """Create the single shared KModel (kokoro reuses one instance across
    all language pipelines).  The first call downloads the weights."""
    global _shared_model
    with _lock:
        if _shared_model is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _shared_model = KModel(repo_id=REPO_ID).to(device).eval()
        return _shared_model


def get_pipeline(lang_code: str) -> Any:
    """Return the cached KPipeline for a kokoro language code, creating it
    on first use (downloads the voice pack +, for English, en_core_web_sm)."""
    with _lock:
        pipe = _pipelines.get(lang_code)
        if pipe is None:
            pipe = KPipeline(lang_code=lang_code, repo_id=REPO_ID, model=_get_model())
            _pipelines[lang_code] = pipe
        return pipe


def _wav_bytes(pcm: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono audio as a 16-bit PCM WAV file."""
    pcm = np.clip(pcm, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16.tobytes())
    return buf.getvalue()


def synthesize_wav(text: str, voice: str, speed: float = 1.0) -> bytes:
    """Render ``text`` with kokoro's ``voice`` and return WAV bytes.

    CPU-bound inference runs under a lock so concurrent requests queue
    instead of thrashing.  Raises TTSUnavailableError when the extra is not
    installed, ValueError for empty text / unknown voice.
    """
    if not TTS_AVAILABLE:
        raise TTSUnavailableError(TTS_IMPORT_ERROR)
    text = (text or "").strip()
    if not text:
        raise ValueError("Text is empty.")
    voice = (voice or "").strip()
    if voice not in ALL_VOICES:
        raise ValueError(f"Unknown voice {voice!r}.")
    lang_code = voice[0]  # kokoro voice names are {lang}{gender}_{name}
    pipe = get_pipeline(lang_code)
    chunks: list[np.ndarray] = []
    with _lock:  # serialize inference (torch on CPU)
        for result in pipe(text, voice=voice, speed=speed):
            audio = result.audio
            if audio is None:
                continue
            arr = audio.numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio)
            chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
    if not chunks:
        raise ValueError("Synthesis produced no audio.")
    # ~150 ms of silence between chunks (sentence splits).
    pieces: list[np.ndarray] = []
    for i, chunk in enumerate(chunks):
        if i:
            pieces.append(np.zeros(int(SAMPLE_RATE * CHUNK_GAP_S), dtype=np.float32))
        pieces.append(chunk)
    return _wav_bytes(np.concatenate(pieces), SAMPLE_RATE)


def describe() -> dict:
    """Payload for GET /api/tts/status: availability + the voice catalog."""
    return {
        "available": TTS_AVAILABLE,
        "error": TTS_IMPORT_ERROR or None,
        "sample_rate": SAMPLE_RATE,
        "default_voice": DEFAULT_VOICE,
        "languages": [
            {"code": code, "label": label, "voices": list(VOICES[code])}
            for code, label in LANGUAGES
        ],
    }
