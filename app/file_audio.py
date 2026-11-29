"""File-mode audio support.

Decodes arbitrary audio files (wav, mp3, m4a, flac, ogg, …) to 16 kHz mono
PCM16 bytes — the format the SpeechSegmenter expects — and keeps
bookkeeping for files picked via the UI's "Browse" button (saved under the
system temp dir and swept periodically).
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
from faster_whisper.audio import decode_audio

#: Root for files picked via the UI's "Browse" button; swept on each upload.
UPLOAD_DIR = Path(tempfile.gettempdir()) / "whisper-live-uploads"
#: Delete uploaded files older than this (seconds).
UPLOAD_MAX_AGE_S = 3600
#: Glob pattern for uploaded files (only these are ever swept).
UPLOAD_GLOB = "upload_*"
#: Suffixes accepted by /api/upload (lowercase, with dot).
ALLOWED_SUFFIXES = frozenset(
    {
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".opus",
        ".aac",
        ".wma",
        ".aiff",
        ".aif",
    }
)
#: Maximum accepted upload size (bytes). 100 MB is generous for a clip.
UPLOAD_MAX_BYTES = 100 * 1024 * 1024


def decode_to_pcm16(path: str) -> bytes:
    """Decode an audio file to 16 kHz mono PCM16 bytes (what the
    segmenter expects).  faster-whisper's ``decode_audio`` resamples to
    16 kHz mono and returns float32 in [-1, 1], so convert to int16."""
    audio = decode_audio(path, sampling_rate=16000)
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def sweep_uploads(now: float | None = None) -> int:
    """Remove uploaded files that have not been used recently.

    Returns the number of files deleted.  ``now`` is injectable for tests.
    """
    cutoff = (now if now is not None else time.time()) - UPLOAD_MAX_AGE_S
    deleted = 0
    try:
        for old in UPLOAD_DIR.glob(UPLOAD_GLOB):
            if old.is_file() and old.stat().st_mtime < cutoff:
                try:
                    old.unlink()
                    deleted += 1
                except OSError:
                    pass
    except OSError:
        pass
    return deleted
