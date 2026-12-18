# audio-processing-tools

AI assisted tools for transcribing or translating audio through clips or live audio stream.

## Whisper Live Transcriber (web app)

A Python web app that captures microphone audio in the browser (16 kHz mono
PCM16), streams it via websocket to a local FastAPI app, and transcribes it
**in-process** with [`whisper-ctranslate2`](https://pypi.org/project/whisper-ctranslate2/)
(CTranslate2 + faster-whisper — up to 4x faster than openai/whisper at the
same accuracy while using less memory).

### Screenshots

All of the screenshots below are real captures of the running app — every one
was produced by [`tests/capture_screenshots.py`](tests/capture_screenshots.py),
which drives headless Google Chrome over CDP, feeds deterministic TTS speech
through the genuine mic path, and lets the real Whisper pipeline do the work
(regenerate them with `poetry run python tests/capture_screenshots.py`).

**Live mode** — timestamped segments appear as utterances are transcribed; the
Chinese segment shows its English translation line beneath it (translated by
the `WHISPER_LIVE_TRANSLATE_MODEL` fallback while `turbo` transcribes).

![Live mode](docs/images/live-mode.png)

**File mode** — the same pipeline applied to a whole file: the transcript
renders as one continuous paragraph (no per-utterance timestamps) with the
English translation as a second paragraph, closed by a muted summary line:
word count · transcription time · VAD-filtered time (the last only when the
filter actually dropped audio).

![File mode](docs/images/file-mode.png)

**Advanced (LLM post-processing)** — the slide-out panel sends the transcript
to an LLM provider (local OpenAI-compatible server, Google Gemini, OpenAI or
Anthropic Claude); the summary appears in a collapsible block below the
transcript.

![Advanced LLM panel](docs/images/llm-panel.png)

**Settings** — theme (Dark / Light / System Default) and interface language
(English / 繁體中文), persisted in `localStorage`.

![Settings](docs/images/settings-modal.png)

**Light theme** — the whole UI in light mode.

![Light theme](docs/images/light-theme.png)

### Features

- **Start / Stop** button to begin and end transcription
- **Model selector** (`turbo` recommended, plus `large-v3`, `medium`,
  `small`, `base`, `tiny`) — all run 100% locally via CTranslate2
  (int8 on CPU)
- **Language selector** (default: auto-detect)
- **Translate to English** toggle (can be flipped mid-session): non-English
  segments show the English translation below the original transcript
  - Chinese output is normalized to Traditional via OpenCC (`s2t`), and a
    prompt nudges Whisper into emitting full-width Chinese punctuation
  - `turbo` has no translation decoder, so it can't translate natively.
    Either pick a non-turbo model, or set
    `WHISPER_LIVE_TRANSLATE_MODEL=large-v3` (any translate-capable model) to
    use a second model for the translation pass while turbo does the
    transcription; without it the UI warns instead of translating
  - Transcription and translation are **pipelined**: each pass runs on its
     own model instance (separate lock, worker thread), so the original
     transcript appears as soon as the fast pass finishes and its translation
     arrives ~1 s later as a follow-up while the next utterance is already
     being transcribed. The fallback model is preloaded at session start so
     the first segment doesn't pay the load time
- **File mode**: transcribe an audio file instead of the mic — type a path
  or use **Browse** (the file is uploaded to the app), with the same
  Model / Language / Translate-to-English settings. The file is decoded
  server-side (PyAV/ffmpeg: wav, mp3, m4a, flac, ogg, …) and runs through
  the same segmentation + VAD pipeline; transcripts stream back utterance
  by utterance and render as **continuous paragraphs** (no per-utterance
  timestamps), with the English translation as a second continuous
  paragraph. A typed path is read by the local app, so it can point at any
  file on your own machine. Browse-picked files are uploaded via
  `POST /api/upload`, saved under the system temp dir
  (`whisper-live-uploads/`) as `upload_<timestamp><ext>`, and swept on each
  upload once older than an hour; the file picker limits the choice to
  `audio/*` (`app/file_audio.py` also defines an extension whitelist and a
  100 MB cap)
- **Live utterance segmentation**: audio is buffered in 30 ms blocks and
  segmented on speech activity (RMS volume threshold + vocal-frequency
  check), so the model only runs on actual utterances
- **Quit** button in the header (top-right): gracefully stops the app
  (`SIGTERM` — the same as `Ctrl-C` in the terminal) and closes the app's
  browser tab (on macOS, via AppleScript; see "Dedicated window" below).
  Alternatively, just close the app's browser window: the app notices that
  no browser is connected anymore and stops itself a few seconds later
  (see "Dedicated window" below)
- **Advanced** panel (header, left of Quit): slide-out panel that sends the
  transcript to an LLM provider — pick one from the **Provider** dropdown:
  a local OpenAI-compatible server (e.g. LM Studio at `http://127.0.0.1:1234/v1`,
  which needs no API key), **Google Gemini**, **OpenAI** or **Anthropic
  Claude** (the three cloud providers require an API key, stored per provider
  in `localStorage` and sent only in POST bodies, never in URLs or server
  logs). Fetch the model list, pick a model, choose the **output language**
  (the same options as the main page's Language dropdown; for Summarize,
  auto means the language of the transcription, for Translate it means
  English), then Summarize or Translate the transcript; the reply appears in
  a collapsible **LLM result** block below the transcript
  - A collapsible **Custom prompt** section sends your own instruction
    verbatim as the system prompt (it fully replaces the built-in one, so
    you control the output language too); one-click preset buttons
    (Pirate, Caveman, Rapper) fill the box with ready-made persona prompts
    to edit or replace before submitting
  - A collapsible **Text to speech (Kokoro-82M)** section reads any text
    aloud in the browser: pick a language and voice, adjust the speed, or
    use **Use transcript** to speak the current transcript. It is an
    optional extra — install it once with
    `poetry run python scripts/install_tts.py` (see "Optional:
    Text-to-speech" below); until then the Speak button is disabled and
    the status line explains how to install it
- **Live transcript** text area fed by the transcriber, with header
  controls: font size −/+ (12–28 px), a **Timestamps** toggle that shows or
  hides each segment's `[HH:MM:SS] lang · Xs audio · VAD −Ys` meta line
  (the choice also applies to the exported file), and **Clear**
- **Export transcript**: downloads the current transcript as a timestamped
  `.txt` file (transcription only — Whisper translations and LLM results
  are not included)
- **Settings** (gear button in the header): theme (**Dark / Light / System
  Default** — System follows the OS appearance) and interface language
  (**English / 繁體中文**); both persist in the browser's `localStorage`
- **Toast** notifications confirm start/stop/file completion, and a
  theme-aware mascot animates through idle → active (looping GIF while
  transcribing) → done (one-shot) states
- **Resizable transcript / log split**: drag the divider between the two
  panels to resize them; a **Logs** slide toggle in the bottom-right corner
  shows/hides the log console (hidden by default)
- No audio is stored — frames are processed in memory only

### Requirements

- Python 3.12+ (tested on 3.14; CTranslate2 ships arm64/x86_64 wheels for
  macOS, Linux and Windows)
- [Poetry](https://python-poetry.org/) for dependency management
  (`whisper-ctranslate2` and the rest are installed via `pyproject.toml`)

### Run

**One-click start** — creates `.venv` (if missing), installs requirements,
starts the app and opens the page in your browser, in a **new browser
window** (not a tab in an existing one) when your default browser is a
well-known one (Chrome, Chromium, Brave, Edge, Vivaldi, Firefox, Safari);
other browsers open as usual:

| Platform | Script |
| --- | --- |
| macOS | `scripts/start-macos.sh` |
| Linux | `scripts/start-linux.sh` |
| Windows | `scripts\start-windows.bat` (double-click) |

**Dedicated window (auto-closing)**: on macOS and Linux the start script
opens the app in its own terminal window (a new Terminal / gnome-terminal
window) and prints the logs there. When the app quits — **Quit** button,
`Ctrl-C`, or simply closing the app's **browser window** — the terminal
window closes automatically after a short farewell. The browser-window case
works because the page keeps a websocket open the whole time (and
reconnects within ~2 s on a reload): once the last connection is gone and
nothing reconnects within a 5 s grace period, the app stops itself
(`SIGTERM`, same as **Quit** / `Ctrl-C`). If you open extra tabs, closing
one of them does not stop the app while another tab is still connected.
This relies on your terminal's "close the window when the shell exits"
setting being at its default. A `WHISPER_LIVE_DEDICATED` flag (set by the
start scripts, and tested as a relaunch guard) enables this auto-stop;
re-running the script just opens one fresh window. On Windows a
double-clicked console window already closes on its own when the bat ends.

**Browser tab auto-close**: browsers only let a page close a tab it opened
itself (`window.close()` is blocked for ordinary tabs), so the macOS start
script closes the app's tab from the shell via AppleScript — any tab whose
URL is the app's URL, in whichever of the common browsers (Safari, Chrome,
Chromium, Brave, Edge, Vivaldi) are already running. Nothing launches, and
a missing browser or a denied permission is skipped silently. The first
time, macOS shows a one-time Automation prompt ("Terminal is trying to
control \<browser\>") — click **Allow** once. On Linux/Windows, or when
running `uvicorn` directly (bypassing the start script), the tab is left
open showing "App stopped" and can be closed manually.

> Caveat: if you run `uvicorn` directly in your own terminal (bypassing the
> start script), **Quit** stops the app and returns you to your shell
> prompt — we intentionally never kill a user-owned shell, and closing the
> browser window likewise leaves the app running (no `WHISPER_LIVE_DEDICATED`
> flag, so the auto-stop above is disabled).

Manual:

```bash
poetry install

poetry run uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Open **http://localhost:8080**, pick a model (and language if desired),
allow microphone access, and press **Start**.

> Note: `localhost` is a secure context, so browser microphone access works
> over plain `http://`.

**Access from other devices on the local network**: the start scripts bind to
`0.0.0.0` (all interfaces) and print the LAN URL(s) at startup, e.g.
`http://192.168.1.42:8080` — open that from another device on the same
network (make sure the firewall allows inbound TCP 8080). Note that plain
`http://<LAN-IP>` is **not** a secure context, so browser microphone access
(live transcription) will be blocked on those devices; file transcription and
all other features still work. For live mic access from another device you
need HTTPS (e.g. a reverse proxy with a trusted certificate) or to use the
local browser on the host machine.

**First run downloads the model** (e.g. `turbo` ≈ 1.6 GB) from Hugging Face
into `.cache/whisper-ctranslate2/` (gitignored); the UI shows a
“Loading model” status until it is ready. Subsequent starts load it from
cache.

### Optional: Text-to-speech (Kokoro-82M)

The Advanced panel also has a **Text to speech** section that renders text
to 24 kHz audio with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
(via `kokoro` + `misaki`). It is an **optional extra**: its dependencies
(`kokoro`, `misaki`, `torch`, …) live in `requirements-tts.txt` instead of
`pyproject.toml`, because upstream declares `requires-python <3.13` while
this app targets Python 3.14 — the install command ignores that marker:

```bash
poetry run python scripts/install_tts.py
```

The script installs the extra into the current environment (and best-effort
downloads the English spaCy model `misaki[en]` uses for number/currency
expansion); **restart the app** afterwards. The first synthesis downloads
the model weights (~330 MB) and voice packs from Hugging Face and caches
them; later requests are fast.

Notes:

- 8 languages are offered (American/British English, Spanish, French,
  Hindi, Italian, Portuguese, Chinese Mandarin). Japanese voices are excluded
  because `misaki[ja]` needs `pyopenjtalk`, which has no cp314/arm64 wheel.
- The app works fully without the extra — the TTS section just reports
  “not installed” and everything else is unaffected.

### How it works

```
Browser (getUserMedia → AudioContext → 16kHz PCM16)
   │  ws (binary audio up, JSON transcripts down)
   ▼
FastAPI app (app/main.py)
   │  SpeechSegmenter (app/live_buffer.py)  — 30ms blocks, RMS + vocal-band
   │  gating, emits utterance on ~2s silence / 30s max
   ▼
whisper-ctranslate2 (app/transcriber.py)   — CTranslate2 + faster-whisper,
   int8 on CPU, VAD filter (silero), one asyncio lock per model instance
   (transcribe/translate overlap), each inference runs in a worker thread

File mode: the file is decoded to 16 kHz mono (faster-whisper's
decode_audio / PyAV) and fed through the same SpeechSegmenter, so the
whole pipeline (segmentation, VAD, parallel transcribe + pipelined
translation) is identical to live mode — only the rendering differs
(continuous paragraphs instead of timestamped segments).
```

- Browser → app: `{"type":"start","model":"turbo","language":...}`,
  `{"type":"set_translate","translate":bool}` (the Translate toggle, which
  can be flipped mid-session), `{"type":"stop"}` (halts the live session
  and cancels any in-progress file-mode job — see the file-mode bullet
  below), and binary PCM16 frames (~4 KB / ~250 ms chunks).
- App → browser: `{"type":"status", ...}` (`loading_model`, `connected`,
  `processing_file`, `idle`, `disconnected`),
  `{"type":"error"|"warning", ...}`, plus one
  `{"text": "...", "is_final": true, "language": "en", "duration": 6.5,
  "vad_removed": 1.4, "ts": <epoch ms>}` per completed utterance — rendered
  in the UI as separate paragraphs, each prefixed with
  `[HH:MM:SS] lang · Xs audio · VAD −Ys`. When translation is enabled and
  the utterance is non-English, the transcript is sent as soon as the fast
  transcribe pass finishes and the English translation follows a moment
  later as `{"type": "translation", "ts": <same epoch ms>, "text": "..."}`,
  which the UI attaches in place under its segment.
- File mode: after `start` (with the chosen model settings) the browser
  sends `{"type": "file", "path": ..., "filename": ...}` — Browse first
  uploads via `POST /api/upload`, which returns the temp-file path — and
  receives one `{"type": "file_done", "filename": ..., "duration_s": ...,
  "segments": N}` once the whole file has been processed (the per-utterance
  messages above keep streaming until then).  The **Stop** button sends
  `{"type":"stop"}`, which cancels the in-flight file job immediately: the
  server cancels the transcription task at its next await point (a blocking
  decode/inference already running in a worker thread finishes but its
  result is discarded), then reports `idle`; the session stays usable, so
  another `start` + `file` run works right away.

The live/VAD tuning follows
[Run Local Speech-to-Text Transcription](https://simonlermen.substack.com/p/run-local-speech-to-text-transcription):

| Setting | Value | Where |
| --- | --- | --- |
| Volume (speech) threshold | `0.02` | `app/live_buffer.py` (`DEFAULT_VOLUME_THRESHOLD`) |
| VAD filter | on (Silero) | `app/transcriber.py` (`live_options()`) |
| Min speech duration | `1500 ms` | both (segments shorter are discarded) |
| Min silence duration | `900 ms` | `app/transcriber.py` |
| Max speech duration | `30 s` | both (longer utterances are flushed) |

### HTTP API

The app also serves plain JSON HTTP endpoints (they back the UI and can be
used from curl or scripts too):

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Serves the web UI |
| `POST /api/upload` | Multipart audio upload for file mode; returns `{"path": ..., "filename": ...}` (the browser then sends `{"type":"file","path":...}` over `/ws`) |
| `POST /api/llm/models` | Body `{"provider", "url", "api_key"}` — proxies the provider's model-list endpoint (custom/OpenAI/Claude: OpenAI-compatible `/models`; Gemini: `models/` list filtered to `generateContent`); returns `{"models": [...]}`. POST (not GET) so API keys never hit the access log |
| `POST /api/llm/run` | Body `{"provider", "url", "api_key", "model", "action", "text", "language", "prompt"}` → `{"action", "model", "text"}`; `provider` is `custom`, `gemini`, `openai` or `claude` (`url` only used by `custom`); `action` is `summarize`, `translate` or `custom` (custom requires `prompt`) |
| `GET /api/tts/status` | Optional TTS extra: availability + voice catalog (`{"available": bool, "error", "sample_rate", "default_voice", "languages": [{"code", "label", "voices"}]}`) |
| `POST /api/tts/speak` | Body `{"text", "voice", "speed"}` → `audio/wav` (24 kHz mono); 503 when the extra is not installed |
| `POST /api/quit` | Graceful shutdown (same as `Ctrl-C`; returns `{"status": "quitting"}`) |
| `WS /ws` | The browser websocket — protocol documented under "How it works" |

### Environment variables

| Variable | Default | Effect | Where |
| --- | --- | --- | --- |
| `WHISPER_LIVE_TRANSLATE_MODEL` | unset | Model used for the English translation pass when the selected model cannot translate (e.g. `turbo`); lazily loaded, preloaded at session start | `app/transcriber.py` |
| `WHISPER_LIVE_FAKE_TRANSCRIBER` | unset | `1`/`true` replaces the Whisper model with a scripted fake transcriber — no model download needed (used by the smoke test) | `app/transcriber.py` |
| `WHISPER_LIVE_DEDICATED` | unset | `1` enables dedicated-window auto-stop: the app `SIGTERM`s itself a few seconds after its last browser connection drops (set by the start scripts) | `app/dedicated.py` |

### Tests

```bash
# Fake transcriber (no model download) + real segmenter, end-to-end via websocket
WHISPER_LIVE_FAKE_TRANSCRIBER=1 poetry run python tests/smoke_test.py
```

Set `WHISPER_LIVE_FAKE_TRANSCRIBER=1` any time you want to exercise the app
without loading a model.

The UI screenshots in [`docs/images/`](docs/images) are regenerated by the
capture harness (headless Chrome + CDP, real pipeline):

```bash
poetry run python tests/capture_screenshots.py
```


