"""Per-browser transcription session and file-mode pipeline.

A session buffers incoming PCM16 audio (live mic frames, or chunks of a
decoded file), segments it into utterances (see app.live_buffer) and
transcribes each utterance with the in-process whisper-ctranslate2
backend (see app.transcriber), pushing results back over the browser
websocket.  File mode reuses the exact same per-utterance pipeline, so
transcript + pipelined-translation messages stream back just like live
mode (see ``transcribe_file``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from fastapi import WebSocket

from .file_audio import decode_to_pcm16
from .live_buffer import SAMPLE_RATE, SpeechSegmenter
from .transcriber import can_translate, get_fallback_translator

if TYPE_CHECKING:  # avoid a hard import cycle at module load time
    from .transcriber import LocalTranscriber

log = logging.getLogger("whisper-live")

#: Fire-and-forget tasks spawned by sessions (segment processing, file mode).
#: Tracked so they are not garbage-collected mid-flight and their exceptions
#: are logged instead of silently swallowed.
_pending_tasks: set[asyncio.Task] = set()


def spawn(coro: Coroutine, *, name: str | None = None) -> asyncio.Task:
    """Schedule ``coro`` as a fire-and-forget task with proper bookkeeping.

    The task is kept in a module-level set until it completes (so the event
    loop cannot garbage-collect it mid-flight) and any exception is logged.
    """
    task = asyncio.create_task(coro, name=name)
    _pending_tasks.add(task)

    def _done(t: asyncio.Task) -> None:
        _pending_tasks.discard(t)
        if not t.cancelled() and (exc := t.exception()) is not None:
            log.warning("Background task %s failed: %s", t.get_name(), exc)

    task.add_done_callback(_done)
    return task


#: CJK ideographs + kana: these scripts write words as characters (no spaces),
#: so each such character counts as one word in a transcript tally.
_CJK_WORD_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿]")
#: Every other run of letters/digits (Latin, Hangul, Cyrillic, …) is one word —
#: the usual whitespace-delimited notion, applied to non-CJK scripts.
_OTHER_WORD_RE = re.compile(r"[^\W_]+")


def count_words(text: str) -> int:
    """Word count of a transcript, safe for mixed scripts.

    Chinese and Japanese are written without spaces, so each CJK ideograph /
    kana character counts as one word; every other run of letters/digits
    (Latin, Hangul, Cyrillic, …) counts as one word.  Punctuation never
    counts.  Used for the file-mode end-of-transcription summary.
    """
    cjk = _CJK_WORD_RE.sub(" ", text)
    return len(_CJK_WORD_RE.findall(text)) + len(_OTHER_WORD_RE.findall(cjk))


class TranscriptionSession:
    """Buffers incoming PCM16 audio, segments it into utterances, and
    transcribes each utterance with the in-process whisper-ctranslate2
    backend, pushing results back over the browser websocket."""

    def __init__(
        self,
        browser_ws: WebSocket,
        transcriber: LocalTranscriber,
        language: str | None,
        translate: bool = False,
    ) -> None:
        self.browser_ws = browser_ws
        self.transcriber = transcriber
        #: Normalized to a concrete string (never None) so downstream code
        #: can rely on it being a language code.
        self.language = (language or "auto").strip()
        #: When enabled, non-English segments are also translated to English.
        self.translate = translate
        self.segmenter = SpeechSegmenter()
        self._running = False
        self._task: asyncio.Task | None = None
        #: True while a file-mode transcription is in flight (one at a time).
        self._processing_file = False
        #: Number of segments successfully transcribed this session.
        self._processed = 0
        #: Words transcribed this session (file-mode summary; see count_words).
        self._words = 0
        #: Seconds the VAD filter dropped across all segments this session.
        self._vad_removed_s = 0.0

    # -- public state ---------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def processed_count(self) -> int:
        return self._processed

    @property
    def word_count(self) -> int:
        return self._words

    @property
    def vad_removed_seconds(self) -> float:
        return self._vad_removed_s

    @property
    def is_processing_file(self) -> bool:
        return self._processing_file

    def begin_file_processing(self) -> bool:
        """Acquire the file-mode slot; returns False if another file is in flight."""
        if self._processing_file:
            return False
        self._processing_file = True
        return True

    def end_file_processing(self) -> None:
        self._processing_file = False

    # -- lifecycle ------------------------------------------------------

    def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._loop())

    async def stop(self, flush_buffer: bool = True) -> None:
        """Cancel the listener task and, by default, flush any remaining utterance.

        ``flush_buffer=False`` skips the trailing flush — used for an
        immediate file-mode stop, where no further output is expected.
        """
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._task = None
        if flush_buffer:
            # Transcribe any utterance still in the segmenter's buffer.
            remaining = self.flush_remaining()
            if remaining is not None:
                spawn(self.process_segment(remaining), name="transcribe-segment")

    async def _loop(self) -> None:
        """Keeps the session alive until stopped."""
        try:
            while self._running:
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            pass

    # -- audio feeding --------------------------------------------------

    def feed_audio(self, pcm16: bytes) -> list[np.ndarray]:
        """Feed raw PCM16 audio; returns the completed segments (no processing).

        Used by file mode, which tracks the returned segments explicitly so it
        can wait for them before sending ``file_done``.  Live mode uses
        :meth:`feed` instead (fire-and-forget).
        """
        return self.segmenter.feed(pcm16)

    def flush_remaining(self) -> np.ndarray | None:
        """Flush the segmenter; returns any in-flight utterance (or None)."""
        return self.segmenter.flush()

    def feed(self, pcm_bytes: bytes) -> None:
        """Called for every binary frame from the browser (live mode).

        Spawns a fire-and-forget processing task per completed segment.
        """
        if not self._running:
            return
        for segment in self.feed_audio(pcm_bytes):
            spawn(self.process_segment(segment), name="transcribe-segment")

    # -- per-utterance pipeline ------------------------------------------

    async def process_segment(self, segment: np.ndarray) -> None:
        duration = len(segment) / SAMPLE_RATE
        log.info("Transcribing %.1fs segment (model=%s)", duration, self.transcriber.model)
        try:
            result = await self.transcriber.transcribe(segment, self.language)
        except Exception as exc:  # noqa: BLE001
            log.warning("Transcription failed: %s", exc)
            return
        text = result.get("text")
        if not text:
            return
        self._processed += 1
        # Accumulate the file-mode summary stats (word count, VAD-filtered
        # time).  Live mode ignores them; a file run always starts a fresh
        # session, so these are exactly the per-file totals.
        self._words += count_words(text)
        vad = result.get("vad_removed")
        if isinstance(vad, (int, float)) and vad > 0:
            self._vad_removed_s += float(vad)
        language = result.get("language") or self.language
        if not isinstance(language, str):  # defensive; transcriber should return a string
            language = self.language
        ts = int(time.time() * 1000)
        message = {
            "text": text,
            "is_final": True,
            "language": language,
            "duration": result.get("duration", round(duration, 3)),
            "vad_removed": result.get("vad_removed"),
            "ts": ts,
        }
        # Send the transcript immediately; the (slower) English translation
        # follows as a {"type": "translation"} message once ready.  The two
        # passes use different model instances, so while large-v3 translates
        # this segment, turbo is already transcribing the next one.
        try:
            await self.browser_ws.send_json(message)
        except Exception:  # noqa: BLE001 - any send failure means the browser is gone
            log.info("Browser gone; stopping session")
            self._running = False
            return
        if self.translate and (language or "").lower() != "en":
            translation = await self._translate_segment(language, segment)
            if translation:
                try:
                    await self.browser_ws.send_json(
                        {"type": "translation", "ts": ts, "text": translation}
                    )
                except Exception:  # noqa: BLE001 - any send failure means the browser is gone
                    log.info("Browser gone; stopping session")
                    self._running = False

    async def _translate_segment(self, language: str, segment: np.ndarray) -> str | None:
        """Run the translate pass, picking the right model for it.

        Uses the session's own model when it supports translate, otherwise
        the WHISPER_LIVE_TRANSLATE_MODEL fallback (turbo has no translation
        decoder).  Runs on the translator's own lock, so it overlaps with
        transcription of other segments.
        """
        try:
            translator: LocalTranscriber | None
            if can_translate(self.transcriber.model):
                translator = self.transcriber
            else:
                translator = await get_fallback_translator()
            if translator is None:
                return None
            return await translator.translate(language, segment)
        except Exception as exc:  # noqa: BLE001
            log.warning("Translation failed: %s", exc)
            return None


async def transcribe_file(
    browser_ws: WebSocket,
    session: TranscriptionSession,
    path: str,
    filename: str,
) -> None:
    """Decode an audio file and run it through the session's existing
    pipeline: 16 kHz decode → SpeechSegmenter → per-segment process_segment
    (so transcript + pipelined translation follow-ups stream back exactly
    like live mode), ending with a ``file_done`` message."""
    t0 = time.perf_counter()
    file = Path(path).expanduser()
    if not file.is_file():
        await browser_ws.send_json({"type": "error", "message": f"File not found: {path}"})
        return
    if not session.begin_file_processing():
        await browser_ws.send_json(
            {"type": "warning", "message": "Another file is already being processed."}
        )
        return
    try:
        await browser_ws.send_json(
            {
                "type": "status",
                "status": "processing_file",
                "message": f"Decoding {filename}…",
            }
        )
        # Decode (and resample to 16 kHz mono PCM16) in a worker thread.
        try:
            pcm16 = await asyncio.to_thread(decode_to_pcm16, str(file))
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed to decode %s: %s", path, exc)
            await browser_ws.send_json(
                {
                    "type": "error",
                    "message": (
                        f"Could not decode {filename!r}: {exc} "
                        "(expected wav, mp3, m4a, flac, ogg, …)"
                    ),
                }
            )
            return
        duration_s = len(pcm16) / 2 / SAMPLE_RATE
        log.info(
            "Transcribing file %s (%.1fs, model=%s)",
            filename,
            duration_s,
            session.transcriber.model,
        )
        # Feed the segmenter in chunks (it re-blocks internally); each
        # emitted utterance is processed concurrently, same as live mode.
        chunk = 256 * 1024
        pending: list[asyncio.Task] = []
        for i in range(0, len(pcm16), chunk):
            if not session.is_running:
                break
            for segment in session.feed_audio(pcm16[i : i + chunk]):
                pending.append(
                    asyncio.create_task(session.process_segment(segment), name="transcribe-segment")
                )
        if session.is_running:
            # Transcribe any utterance still open at end of file.
            remaining = session.flush_remaining()
            if remaining is not None:
                pending.append(
                    asyncio.create_task(
                        session.process_segment(remaining), name="transcribe-segment"
                    )
                )
        # Wait for all segments (and their translations) so file_done is
        # accurate and no transcript message arrives after it.
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await browser_ws.send_json(
            {
                "type": "file_done",
                "filename": filename,
                "duration_s": round(duration_s, 1),
                "segments": session.processed_count,
                # End-of-transcription summary: word count, wall-clock time
                # the whole file pipeline took, and the total seconds the
                # VAD filter dropped across all segments.
                "words": session.word_count,
                "transcribe_s": round(time.perf_counter() - t0, 1),
                "vad_removed_s": round(session._vad_removed_s, 1),
            }
        )
        if session.processed_count == 0:
            await browser_ws.send_json(
                {"type": "warning", "message": f"No speech detected in {filename}."}
            )
    finally:
        session.end_file_processing()
