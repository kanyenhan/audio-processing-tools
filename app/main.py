"""Live Whisper transcription web app (FastAPI entry point).

Serves a browser UI that captures microphone audio as 16 kHz mono PCM16
and streams it over websockets to this app.  Audio is segmented into
utterances (app.live_buffer) and transcribed in-process with
whisper-ctranslate2 (CTranslate2 + faster-whisper, app.transcriber).
Transcript results are sent back to the browser as JSON.

File mode: an audio file is either referenced by path (or uploaded to
POST /api/upload) and processed the same way — decoded server-side to
16 kHz mono PCM16, segmented, and streamed back utterance by utterance.

Module layout:
  app.transcriber   in-process Whisper backend (model cache, VAD options)
  app.live_buffer   speech segmentation of streamed PCM16 audio
  app.session       per-browser session: live loop + file-mode pipeline
  app.file_audio    audio-file decoding + upload bookkeeping
  app.dedicated     dedicated-window auto-stop (quit when the browser closes)
  app.llm           LLM post-processing proxy helpers (advanced panel)
  app.tts           optional Kokoro-82M text-to-speech (advanced panel)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
from pathlib import Path
from typing import cast

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.responses import Response
from whisper_ctranslate2.commandline import MODEL_NAMES

from .dedicated import BrowserCloseWatcher
from .file_audio import UPLOAD_DIR, sweep_uploads
from .llm import (
    LLM_LANGUAGES,
    LLMAction,
    build_chat_request,
    build_models_request,
    extract_models,
    extract_reply_text,
    http_json,
    llm_error_message,
    llm_prompt,
    normalize_provider,
    require_api_key,
)
from .session import TranscriptionSession, spawn, transcribe_file
from .transcriber import (
    DEFAULT_MODEL,
    can_translate,
    get_fallback_translator,
    transcriber_cache,
    translation_available,
)
from .tts import (
    ALL_VOICES,
    DEFAULT_VOICE,
    TTS_AVAILABLE,
    TTSUnavailableError,
    synthesize_wav,
)
from .tts import (
    describe as tts_describe,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("whisper-live")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATE_DIR = BASE_DIR / "templates"

app = FastAPI(title="Whisper Live Transcriber")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(TEMPLATE_DIR / "index.html")


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)) -> JSONResponse:
    """Save a browser-picked audio file to a temp file for file-mode
    transcription.  Returns the server-side path; the browser then sends
    ``{"type": "file", "path": …}`` over the websocket like a typed path."""
    sweep_uploads()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "audio").suffix.lower()
    dest = UPLOAD_DIR / f"upload_{int(time.time() * 1000)}{suffix}"
    dest.write_bytes(await file.read())
    return JSONResponse({"path": str(dest), "filename": file.filename or dest.name})


# ---------------------------------------------------------------------------
# Advanced: LLM post-processing of the transcript (summarize / translate)
# via the provider selected in the panel: a local OpenAI-compatible server
# (e.g. LM Studio at 127.0.0.1:1234), Google Gemini, OpenAI or Anthropic
# Claude.  The app proxies the calls so the browser never makes cross-origin
# requests to the LLM provider (no CORS concerns) and the UI stays
# single-origin.  Helpers live in app.llm.
# ---------------------------------------------------------------------------


@app.post("/api/llm/models")
async def llm_models(payload: dict) -> JSONResponse:
    """Proxy the selected provider's model-list endpoint so the UI can offer
    its models as a drop-down.  Body: {"provider", "url", "api_key"} —
    "url" applies to the custom (local OpenAI-compatible) provider only.
    The key travels in the request body (not the query string) so it never
    reaches the access log."""
    provider = normalize_provider(str(payload.get("provider") or "custom"))
    api_key = str(payload.get("api_key") or "").strip()
    require_api_key(provider, api_key)
    url, headers = build_models_request(provider, str(payload.get("url") or ""), api_key)
    try:
        data = await asyncio.to_thread(http_json, "GET", url, None, 30.0, headers)
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Cannot fetch the model list: {llm_error_message(exc)}"
        ) from exc
    models = extract_models(provider, data)
    log.info("LLM model list (%s): %d models", provider, len(models))
    return JSONResponse({"models": models})


@app.post("/api/llm/run")
async def llm_run(payload: dict) -> JSONResponse:
    """Send the transcript to the selected LLM provider (custom local /
    Gemini / OpenAI / Claude) with a summarize/translate/custom prompt and
    return its reply.  Body: {"provider", "url", "api_key", "model",
    "action", "text", "language", "prompt"}.  Generous timeout: a large
    model can take minutes to generate."""
    action = str(payload.get("action") or "").strip()
    model = str(payload.get("model") or "").strip()
    text = str(payload.get("text") or "").strip()
    language = str(payload.get("language") or "auto").strip() or "auto"
    if action not in ("summarize", "translate", "custom"):
        raise HTTPException(
            status_code=400,
            detail=f"Unknown action {action!r}; use summarize, translate or custom.",
        )
    # Validated above; narrow to the Literal type for llm_prompt.
    action = cast(LLMAction, action)
    provider = normalize_provider(str(payload.get("provider") or "custom"))
    api_key = str(payload.get("api_key") or "").strip()
    require_api_key(provider, api_key)
    custom_prompt = str(payload.get("prompt") or "").strip()
    if action == "custom" and not custom_prompt:
        raise HTTPException(status_code=400, detail="Missing custom prompt.")
    if language != "auto" and language not in LLM_LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unknown language {language!r}.")
    if not model:
        raise HTTPException(status_code=400, detail="Missing LLM model.")
    if not text:
        raise HTTPException(status_code=400, detail="Transcript is empty.")
    url, headers, body = build_chat_request(
        provider,
        str(payload.get("url") or ""),
        api_key,
        model,
        llm_prompt(action, language, custom_prompt),
        f"Transcription:\n{text}",
        0.3,
    )
    try:
        data = await asyncio.to_thread(http_json, "POST", url, body, 600.0, headers)
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"LLM request failed: {llm_error_message(exc)}"
        ) from exc
    result_text = extract_reply_text(provider, data)
    log.info(
        "LLM %s via %s/%s (lang=%s): %d chars in, %d out",
        action,
        provider,
        model,
        language,
        len(text),
        len(result_text),
    )
    return JSONResponse({"action": action, "model": model, "text": result_text})


# ---------------------------------------------------------------------------
# Text-to-speech (Kokoro-82M): optional extra, see app/tts.py and
# requirements-tts.txt.  When the extra is missing the endpoints answer
# 503 with an install hint instead of crashing at import time.
# ---------------------------------------------------------------------------

_TTS_INSTALL_HINT = (
    "TTS extra not installed — run: poetry run python scripts/install_tts.py, then restart the app."
)


@app.get("/api/tts/status")
async def tts_status() -> JSONResponse:
    """TTS availability + the voice catalog (backs the UI dropdowns)."""
    return JSONResponse(tts_describe())


@app.post("/api/tts/speak")
async def tts_speak(payload: dict) -> Response:
    """Render ``text`` to a 24 kHz mono WAV with the requested kokoro voice.

    Body: ``{"text": str, "voice": str, "speed": float}``.  The first
    request for a language downloads the model weights + voice pack from
    Hugging Face (English also needs en_core_web_sm), so it can take a
    while; subsequent requests are fast.  Synthesis is serialized server-side.
    """
    if not TTS_AVAILABLE:
        raise HTTPException(status_code=503, detail=_TTS_INSTALL_HINT)
    text = str(payload.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is empty.")
    voice = str(payload.get("voice") or "").strip() or DEFAULT_VOICE
    if voice not in ALL_VOICES:
        raise HTTPException(status_code=400, detail=f"Unknown voice {voice!r}.")
    try:
        speed = float(payload.get("speed") or 1.0)
    except (TypeError, ValueError):
        speed = 1.0
    speed = min(max(speed, 0.5), 2.0)
    log.info("TTS request: voice=%s chars=%d speed=%.2f", voice, len(text), speed)
    try:
        wav = await asyncio.to_thread(synthesize_wav, text, voice, speed)
    except TTSUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc) or _TTS_INSTALL_HINT) from exc
    except Exception as exc:
        log.warning("TTS synthesis failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Speech synthesis failed: {exc}") from exc
    log.info("TTS done: voice=%s -> %d bytes", voice, len(wav))
    return Response(
        content=wav,
        media_type="audio/wav",
        headers={"Content-Disposition": 'inline; filename="speech.wav"'},
    )


def _cannot_translate_warning(model: str) -> dict:
    """Warning sent when the user asks for translation but the selected
    model has no translation decoder (turbo / .en models)."""
    return {
        "type": "warning",
        "message": (
            f"Model {model!r} cannot translate to English. "
            "Pick a non-turbo model, or set "
            "WHISPER_LIVE_TRANSLATE_MODEL (e.g. large-v3) "
            "and restart the app."
        ),
    }


def self_terminate() -> None:
    """Let the /api/quit response flush, then SIGTERM our own process:
    uvicorn shuts down gracefully (flushes in-flight responses, closes
    websockets, runs lifespan cleanup) and the start script's terminal
    window closes automatically once this process exits."""
    time.sleep(0.2)
    os.kill(os.getpid(), signal.SIGTERM)


# --- dedicated-window auto-stop -------------------------------------------
# See app/dedicated.py: when the app runs in a dedicated terminal window
# together with its own browser window (WHISPER_LIVE_DEDICATED=1, set by the
# start scripts), "no browser connection left" is a reliable signal that the
# browser window was closed -> stop the app so the terminal window closes too.
_close_watcher = BrowserCloseWatcher(os.environ.get("WHISPER_LIVE_DEDICATED", "") == "1")


@app.post("/api/quit")
async def quit_app() -> JSONResponse:
    """Stop the app from the UI; the start script's terminal window
    closes automatically once this process exits."""
    _close_watcher.request_shutdown()
    log.info("Quit requested from UI — shutting down")
    return JSONResponse({"status": "quitting"}, background=BackgroundTask(self_terminate))


async def _start_session(browser_ws: WebSocket, data: dict) -> TranscriptionSession | None:
    """Handle a ``start`` control message; returns the new session (or None).

    Sends status/error/warning messages to the browser as needed and starts
    the returned session.  The caller owns stopping any previous session.
    """
    model = (data.get("model") or DEFAULT_MODEL).strip()
    language = (data.get("language") or "auto").strip()
    translate = bool(data.get("translate", False))

    if model not in MODEL_NAMES:
        await browser_ws.send_json(
            {
                "type": "error",
                "message": (f"Unknown model {model!r}. Available: " + ", ".join(MODEL_NAMES)),
            }
        )
        return None

    transcriber = await transcriber_cache.get(model)

    if not transcriber.ready:
        await browser_ws.send_json(
            {
                "type": "status",
                "status": "loading_model",
                "model": model,
                "message": "Loading model (first run downloads it)…",
            }
        )
        try:
            await transcriber.ensure_loaded()
        except Exception as exc:  # noqa: BLE001
            log.warning("Model load failed: %s", exc)
            await browser_ws.send_json(
                {"type": "error", "message": f"Failed to load model {model!r}: {exc}"}
            )
            return None

    if translate and not translation_available(model):
        await browser_ws.send_json(_cannot_translate_warning(model))

    if translate and not can_translate(model):
        # Preload the fallback translator (if configured) before starting the
        # session so the first segment's translation doesn't pay the load time.
        try:
            await get_fallback_translator()
        except Exception as exc:  # noqa: BLE001
            log.warning("Fallback translator preload failed: %s", exc)
            await browser_ws.send_json(
                {
                    "type": "warning",
                    "message": (
                        "Translation model failed to load; "
                        "translations will be retried per segment."
                    ),
                }
            )

    log.info("Session started (model=%s, language=%s, translate=%s)", model, language, translate)
    await browser_ws.send_json(
        {
            "type": "status",
            "status": "connected",
            "model": model,
            "url": f"whisper-ctranslate2/{model}",
        }
    )

    session = TranscriptionSession(browser_ws, transcriber, language, translate=translate)
    session.start()
    return session


@app.websocket("/ws")
async def browser_ws_endpoint(browser_ws: WebSocket) -> None:
    """Browser-side websocket: control messages + streaming audio.

    Browser -> app messages:
      {"type": "start", "model": "turbo", "language": "auto"|code,
       "translate": bool}
      {"type": "file", "path": "/path/or/upload/audio.mp3",
       "filename": "audio.mp3"}   (file mode; after a successful start)
      {"type": "stop"}   (halts the live session and cancels any
                          in-progress file-mode transcription)
      {"type": "set_translate", "translate": bool}
      binary frames (PCM16 16kHz mono audio chunks; live mode)
    App -> browser messages:
      {"type": "status", "status": "loading_model"|"connected"|"disconnected"|"idle"|
       "processing_file", ...}
      {"type": "error"|"warning", "message": "..."}
      {"type": "file_done", "filename": "a.mp3", "duration_s": 61.2,
       "segments": 7, "words": 128, "transcribe_s": 3.4,
       "vad_removed_s": 1.8}
       (file mode: sent once the whole file has been fed through the
       pipeline; the per-utterance messages below keep streaming.
       words / transcribe_s / vad_removed_s are the end-of-transcription
       summary: word count, wall-clock seconds the file pipeline took,
       and seconds the VAD filter dropped across all segments)
      {"text": "...", "is_final": true, "language": "en", "duration": 6.5,
       "vad_removed": 1.4, "ts": 1794106083000}
       (one per completed utterance; sent as soon as the fast transcribe
       pass finishes)
      {"type": "translation", "ts": 1794106083000, "text": "<English>"}
       (follow-up, only for non-English segments when translation is
       enabled; ts matches the segment it belongs to and arrives once the
       slower translate pass completes)
    """
    await browser_ws.accept()
    _close_watcher.note_connected()
    session: TranscriptionSession | None = None
    #: File-mode transcription tasks spawned for this connection.  Only one
    #: job runs at a time (the server rejects duplicates), but every spawned
    #: task is kept so a stop can cancel whichever is in flight.
    file_tasks: list[asyncio.Task] = []

    async def _stop_file_jobs() -> bool:
        """Cancel any in-progress file-mode transcription (immediate stop).

        Returns True if a job was actually cancelled.
        """
        running = [t for t in file_tasks if not t.done()]
        file_tasks.clear()
        for t in running:
            t.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
        return bool(running)

    log.info("Browser connected")
    try:
        while True:
            message = await browser_ws.receive()

            if "bytes" in message and message["bytes"] is not None:
                if session is not None:
                    session.feed(message["bytes"])
                continue

            if "text" not in message or message["text"] is None:
                break

            try:
                data = json.loads(message["text"])
            except json.JSONDecodeError:
                continue

            mtype = data.get("type")

            if mtype == "start":
                # A fresh start supersedes any file job still in flight.
                await _stop_file_jobs()
                if session is not None:
                    await session.stop()
                    session = None
                session = await _start_session(browser_ws, data)

            elif mtype == "set_translate":
                if session is not None:
                    session.translate = bool(data.get("translate", False))
                    log.info(
                        "Translation to English %s", "enabled" if session.translate else "disabled"
                    )
                    if session.translate and not translation_available(session.transcriber.model):
                        await browser_ws.send_json(
                            _cannot_translate_warning(session.transcriber.model)
                        )

            elif mtype == "file":
                # File mode: transcribe (and translate) an audio file that
                # was either referenced by path or uploaded via /api/upload.
                # Must follow a successful "start" (same model settings).
                if session is None:
                    await browser_ws.send_json(
                        {"type": "error", "message": "No session; send start first."}
                    )
                    continue
                path = str(data.get("path") or "").strip()
                if not path:
                    await browser_ws.send_json({"type": "error", "message": "Missing file path."})
                    continue
                filename = str(data.get("filename") or Path(path).name)
                # Run in its own task so further messages (stop, set_translate)
                # are still served while the file is being processed.
                file_tasks[:] = [t for t in file_tasks if not t.done()]
                file_tasks.append(
                    spawn(
                        transcribe_file(browser_ws, session, path, filename),
                        name="transcribe-file",
                    )
                )

            elif mtype == "stop":
                stopped_file = await _stop_file_jobs()
                if session is not None:
                    # A file-mode stop halts immediately: skip flushing the
                    # segmenter buffer (a live stop keeps the flush).
                    await session.stop(flush_buffer=not stopped_file)
                    session = None
                await browser_ws.send_json(
                    {"type": "status", "status": "idle", "message": "Stopped"}
                )
            else:
                await browser_ws.send_json(
                    {"type": "error", "message": f"Unknown message type: {mtype}"}
                )
    except WebSocketDisconnect:
        log.info("Browser disconnected")
    except Exception as exc:  # noqa: BLE001
        log.warning("Browser websocket error: %s", exc)
    finally:
        await _stop_file_jobs()
        if session is not None:
            await session.stop()
        _close_watcher.note_disconnected()
