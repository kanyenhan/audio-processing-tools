// Shared DOM element references and mutable app state.
//
// Every feature module imports what it needs from here, so there is one
// source of truth for both and no module relies on script load order.
// The `state` object holds everything that changes at runtime; plain
// exported consts are DOM elements and fixed settings.

export const TARGET_SAMPLE_RATE = 16000;

// --- top bar ----------------------------------------------------------------
export const statusDot = document.getElementById("status-dot");
export const statusText = document.getElementById("status-text");
export const quitBtn = document.getElementById("quit-btn");

// --- hero zone (mascot art) ---------------------------------------------------
export const mascotEl = document.getElementById("mascot");

// --- mode bar + control panels ----------------------------------------------
export const modeLiveBtn = document.getElementById("mode-live");
export const modeFileBtn = document.getElementById("mode-file");
export const livePanel = document.getElementById("live-panel");
export const filePanel = document.getElementById("file-panel");
export const transcribePanel = document.getElementById("transcribe-panel");

// --- live mode controls -------------------------------------------------------
export const startBtn = document.getElementById("start-btn");
export const stopBtn = document.getElementById("stop-btn");
export const modelSelect = document.getElementById("model");
export const langSelect = document.getElementById("language");
export const translateChk = document.getElementById("translate-en");

// --- file mode controls --------------------------------------------------------
export const filePathEl = document.getElementById("file-path");
export const fileInput = document.getElementById("file-input");
export const browseBtn = document.getElementById("browse-btn");
export const transcribeBtn = document.getElementById("transcribe-btn");
export const fileStopBtn = document.getElementById("file-stop-btn");
export const fileStatusEl = document.getElementById("file-status");

// --- transcript panel ------------------------------------------------------------
export const transcriptEl = document.getElementById("transcript");
export const clearBtn = document.getElementById("clear-btn");
export const fontIncBtn = document.getElementById("font-inc-btn");
export const fontDecBtn = document.getElementById("font-dec-btn");
export const metaToggleChk = document.getElementById("meta-toggle");
export const exportBtn = document.getElementById("export-btn");

// --- log console -------------------------------------------------------------------
export const logEl = document.getElementById("log");
export const logsVisibleChk = document.getElementById("logs-visible");
export const splitterEl = document.getElementById("splitter");

// --- advanced panel (LLM post-processing) ---------------------------------------------
export const advancedBtn = document.getElementById("advanced-btn");
export const advancedPanel = document.getElementById("advanced-panel");
export const advancedCloseBtn = document.getElementById("advanced-close");
export const llmProviderSel = document.getElementById("llm-provider");
export const llmUrlEl = document.getElementById("llm-url");
export const llmUrlField = document.getElementById("llm-url-field");
export const llmApiKeyEl = document.getElementById("llm-api-key");
export const llmApiKeyLabel = document.getElementById("llm-apikey-label");
export const llmModelSel = document.getElementById("llm-model");
export const llmLangSel = document.getElementById("llm-language");
export const llmFetchModelsBtn = document.getElementById("llm-fetch-models");
export const summarizeBtn = document.getElementById("summarize-btn");
export const translateBtn = document.getElementById("translate-btn");
export const customPromptEl = document.getElementById("llm-custom-prompt");
export const customPromptSubmitBtn = document.getElementById("custom-prompt-submit");
export const llmStatusEl = document.getElementById("llm-status");

// --- TTS section (Kokoro-82M speech synthesis, inside the advanced panel) ----
export const ttsTextEl = document.getElementById("tts-text");
export const ttsLangSel = document.getElementById("tts-language");
export const ttsVoiceSel = document.getElementById("tts-voice");
export const ttsSpeedEl = document.getElementById("tts-speed");
export const ttsSpeedValEl = document.getElementById("tts-speed-val");
export const ttsSpeakBtn = document.getElementById("tts-speak-btn");
export const ttsFromTranscriptBtn = document.getElementById("tts-from-transcript-btn");
export const ttsAudioEl = document.getElementById("tts-audio");
export const ttsStatusEl = document.getElementById("tts-status");

// --- toast notifications (start / stop transcription) -------------------------------
export const toastContainer = document.getElementById("toast-container");

// --- settings modal (theme picker, gear button in the header) ------------------------
export const settingsBtn = document.getElementById("settings-btn");
export const settingsModal = document.getElementById("settings-modal");
export const settingsCloseBtn = document.getElementById("settings-close");
export const themeRadios = [...document.querySelectorAll('input[name="theme"]')];
export const langRadios = [...document.querySelectorAll('input[name="ui-language"]')];

// --- mutable state shared between modules ----------------------------------------------
export const state = {
  localWs: null,        // the local websocket to the FastAPI app
  running: false,       // a live mic session is active
  userQuit: false,      // true after the user pressed Quit — no reconnects
  appMode: "live",      // "live" | "file"
  connectedWaiter: null, // resolved when a "connected" status arrives
  fileBusy: false,      // a file transcription is in flight (transcribe button label)
  // LLM result block, created on demand and pinned directly below the
  // newest transcript content (ui.js keeps it pinned, llm.js fills it).
  llmOutputEl: null,
  // Last rendered dynamic string (key + args) for the header status bar so it
  // can be re-rendered in the new language when the interface language
  // changes. `literal` holds server-sent text that is not an i18n key.  The
  // file/LLM/TTS status slots keep their own last message inside
  // status-line.js instead.
  lastStatus: null,     // { level, key|null, literal|null, args }
};

// True when the local websocket is open — the single place that knows the
// difference between "no socket yet" and "socket not ready".
export function isWsOpen() {
  return !!state.localWs && state.localWs.readyState === WebSocket.OPEN;
}
