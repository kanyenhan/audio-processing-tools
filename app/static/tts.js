// Text-to-speech section (Kokoro-82M) inside the Advanced panel.
//
// Mirrors llm.js: status strings are i18n keys (re-rendered on language
// switch via settings.js -> refreshTtsStatus), choices persist in
// localStorage, and the language dropdown scopes the voice dropdown.  The
// catalog comes from GET /api/tts/status (the server is the source of truth);
// when the optional extra is missing the Speak button is disabled and the
// status line explains how to install it.

import {
  state,
  ttsTextEl,
  ttsLangSel,
  ttsVoiceSel,
  ttsSpeedEl,
  ttsSpeedValEl,
  ttsSpeakBtn,
  ttsFromTranscriptBtn,
  ttsAudioEl,
  ttsStatusEl,
} from "./state.js";
import { log } from "./ui.js";
import { refreshCustomSelect } from "./custom-select.js";
import { t, isKnownKey } from "./i18n.js";
import { collectTranscriptText } from "./llm.js";

const TTS_LANG_KEY = "whisper-live.tts-language";
const TTS_VOICE_KEY = "whisper-live.tts-voice";
const TTS_SPEED_KEY = "whisper-live.tts-speed";

let ttsBusy = false;
let ttsAvailable = false;
let ttsAudioUrl = null; // object URL of the last synthesis (revoked on replace)

// Language catalog from GET /api/tts/status (server-side source of truth).
const langLabels = {};   // kokoro language code -> UI label
const voicesByLang = {}; // kokoro language code -> [voice names]
const langOrder = [];    // codes, in server order

function saved(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function persist(key, value) {
  try { localStorage.setItem(key, value); } catch { /* ignore */ }
}

// --- status line (same key+args pattern as llm.js) --------------------------
function setTtsStatus(textOrKey, cls, args) {
  const key = isKnownKey(textOrKey) ? textOrKey : null;
  state.lastTtsStatus = { key, literal: key ? null : textOrKey, cls: cls || "", args: args || {} };
  ttsStatusEl.textContent = key ? t(key, args) : (textOrKey || "");
  ttsStatusEl.className = ("file-status " + (cls || "")).trim();
}

// Called by settings.js on an interface-language switch.
export function refreshTtsStatus() {
  const s = state.lastTtsStatus;
  if (!s) return;
  ttsStatusEl.textContent = s.key ? t(s.key, s.args) : (s.literal || "");
  ttsStatusEl.className = ("file-status " + (s.cls || "")).trim();
}

// --- dropdowns ----------------------------------------------------------------
function fillVoiceOptions() {
  const prev = ttsVoiceSel.value;
  ttsVoiceSel.innerHTML = "";
  const names = voicesByLang[ttsLangSel.value] || [];
  for (const name of names) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    ttsVoiceSel.appendChild(opt);
  }
  // Keep the previous choice if it exists in the new language's list,
  // otherwise fall back to the first option.
  if (prev && names.includes(prev)) ttsVoiceSel.value = prev;
  refreshCustomSelect(ttsVoiceSel);
}

function fillLanguageOptions() {
  const prev = ttsLangSel.value;
  ttsLangSel.innerHTML = "";
  for (const code of langOrder) {
    const opt = document.createElement("option");
    opt.value = code;
    opt.textContent = langLabels[code] || code;
    ttsLangSel.appendChild(opt);
  }
  if (prev && langOrder.includes(prev)) ttsLangSel.value = prev;
  refreshCustomSelect(ttsLangSel);
}

// --- synthesis --------------------------------------------------------------------
async function speak() {
  if (ttsBusy) return;
  if (!ttsAvailable) {
    setTtsStatus("tts_status_unavailable", "warn");
    return;
  }
  const text = ttsTextEl.value.trim();
  if (!text) {
    setTtsStatus("tts_status_empty", "warn");
    return;
  }
  const voice = ttsVoiceSel.value;
  const speed = parseFloat(ttsSpeedEl.value) || 1.0;
  ttsBusy = true;
  ttsSpeakBtn.disabled = true;
  setTtsStatus("tts_status_synthesizing", "", { voice });
  log(t("log_tts_action", { voice, chars: text.length }));
  const started = Date.now();
  try {
    const res = await fetch("/api/tts/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, voice, speed }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(data.detail || "HTTP " + res.status);
    }
    const blob = await res.blob();
    if (ttsAudioUrl) URL.revokeObjectURL(ttsAudioUrl);
    ttsAudioUrl = URL.createObjectURL(blob);
    ttsAudioEl.src = ttsAudioUrl;
    ttsAudioEl.hidden = false;
    // Autoplay may be blocked by the browser policy — the <audio> controls
    // remain visible so the user can start it manually.
    await ttsAudioEl.play().catch(() => { /* user presses play instead */ });
    const secs = ((Date.now() - started) / 1000).toFixed(1);
    setTtsStatus("tts_status_done", "", { secs });
    log(t("log_tts_done", { voice, secs }));
  } catch (err) {
    setTtsStatus("tts_status_failed", "err", { error: err.message });
    log(t("log_tts_failed", { error: err.message }), "err");
  } finally {
    ttsBusy = false;
    ttsSpeakBtn.disabled = !ttsAvailable;
  }
}

// --- wiring ---------------------------------------------------------------------------
ttsSpeakBtn.addEventListener("click", speak);

// "Use transcript" fills the TTS text box from the transcript panel (same
// source the LLM actions use: live segments without meta lines, or the
// file-mode paragraph).
ttsFromTranscriptBtn.addEventListener("click", () => {
  const text = collectTranscriptText();
  ttsTextEl.value = text;
  if (!text) setTtsStatus("tts_status_empty", "warn");
  else setTtsStatus("");
});

ttsLangSel.addEventListener("change", () => {
  persist(TTS_LANG_KEY, ttsLangSel.value);
  fillVoiceOptions();
  // If the saved voice belongs to the new language, keep it selected.
  const savedVoice = saved(TTS_VOICE_KEY);
  if (savedVoice && [...ttsVoiceSel.options].some((o) => o.value === savedVoice)) {
    ttsVoiceSel.value = savedVoice;
    refreshCustomSelect(ttsVoiceSel);
  }
});

ttsVoiceSel.addEventListener("change", () => persist(TTS_VOICE_KEY, ttsVoiceSel.value));

ttsSpeedEl.addEventListener("input", () => {
  ttsSpeedValEl.textContent = parseFloat(ttsSpeedEl.value).toFixed(1) + "×";
  persist(TTS_SPEED_KEY, ttsSpeedEl.value);
});
// --- startup: ask the server for the catalog, restore saved choices -------------
async function initTts() {
  let data = {};
  try {
    const res = await fetch("/api/tts/status");
    data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "HTTP " + res.status);
    ttsAvailable = !!data.available;
  } catch {
    ttsAvailable = false; // status endpoint unreachable — treat as unavailable
  }
  for (const lang of data.languages || []) {
    langOrder.push(lang.code);
    langLabels[lang.code] = lang.label;
    voicesByLang[lang.code] = lang.voices || [];
  }
  fillLanguageOptions();

  // Language: saved choice wins, else the language of the server default
  // voice (kokoro voice names start with the language code, e.g. af_heart -> "a").
  const savedLang = saved(TTS_LANG_KEY);
  if (savedLang && langOrder.includes(savedLang)) {
    ttsLangSel.value = savedLang;
  } else if (data.default_voice && langOrder.includes(String(data.default_voice)[0])) {
    ttsLangSel.value = String(data.default_voice)[0];
  }
  fillVoiceOptions();

  const savedVoice = saved(TTS_VOICE_KEY);
  if (savedVoice && [...ttsVoiceSel.options].some((o) => o.value === savedVoice)) {
    ttsVoiceSel.value = savedVoice;
    refreshCustomSelect(ttsVoiceSel);
  }

  const savedSpeed = parseFloat(saved(TTS_SPEED_KEY));
  if (Number.isFinite(savedSpeed)) {
    const clamped = Math.min(Math.max(savedSpeed, 0.5), 2.0);
    ttsSpeedEl.value = String(clamped);
    ttsSpeedValEl.textContent = clamped.toFixed(1) + "×";
  }

  if (!ttsAvailable) {
    ttsSpeakBtn.disabled = true;
    setTtsStatus("tts_status_unavailable", "warn");
    // Surface the server's import error (e.g. a tokenizers/huggingface-hub
    // version conflict) so environment drift is diagnosable from the UI.
    if (data.error) log(t("tts_import_error", { error: data.error }), "err");
  }
}

initTts();