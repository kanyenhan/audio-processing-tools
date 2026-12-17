// Whisper Live Transcriber — browser client (ES module entry point).
//
// Captures microphone audio as 16 kHz mono PCM16 and streams it to the
// local FastAPI app, which transcribes it in-process via
// whisper-ctranslate2.  Feature modules (each wires its own DOM listeners
// at import time):
//
//   state.js     shared DOM element refs + mutable app state
//   storage.js   guarded localStorage helpers (load/save/loadOneOf)
//   status-line.js shared i18n status slots (file / LLM / TTS)
//   ui.js        transcript / log / status rendering, transcript header
//   ws.js        local websocket + server-message dispatch
//   audio.js     microphone capture (16 kHz mono PCM16)
//   live-mode.js live mic session: start/stop
//   file-mode.js file transcription (typed path or Browse upload)
//   llm.js       advanced panel: LLM post-processing
//   tts.js       advanced panel: text-to-speech (Kokoro-82M, optional extra)
//   chrome.js    Quit button, log console, splitter

import "./i18n-init.js"; // apply saved interface language on load (side-effect import, first)
import "./custom-select.js"; // custom dropdown component (side-effect import)
import "./live-mode.js";
import "./file-mode.js";
import "./llm.js";
import "./tts.js"; // text-to-speech panel (side-effect import; optional extra)
import "./chrome.js";
import "./settings.js"; // gear button + theme modal (side-effect import)

import { connectLocalWs } from "./ws.js";
import { setStatus } from "./ui.js";

connectLocalWs();
setStatus("idle", "status_idle_press_start");
