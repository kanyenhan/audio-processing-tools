// Settings modal — gear button in the header + theme picker (Dark / Light /
// System Default) and interface language picker (English / 繁體中文).  Pure
// DOM/localStorage: no websocket or audio knowledge.  The theme itself is
// applied via the data-theme attribute on <html>; base.css maps that to the
// palette (dark is :root's default, light + system via media queries).
// "System Default" needs no JS listener — the CSS follows prefers-color-scheme
// natively.  The interface language is applied via applyLanguage() (see
// i18n.js); the saved choice is applied on load by i18n-init.js, and this
// module wires the interactive path (radio change → apply + persist).

import { settingsBtn, settingsModal, settingsCloseBtn, themeRadios, langRadios } from "./state.js";
import { applyLanguage, LANGUAGES } from "./i18n.js";
import { refreshDynamicStrings, refreshMascotTheme } from "./ui.js";
import { refreshTranscribeBtn } from "./file-mode.js";
import { refreshLlmStatus, refreshLlmLanguageOptions } from "./llm.js";
import { refreshTtsStatus } from "./tts.js";

const THEME_KEY = "whisper-live.theme";
const LANG_KEY = "whisper-live.lang";
const VALID = ["dark", "light", "system"];

function savedTheme() {
  try {
    const v = localStorage.getItem(THEME_KEY);
    if (v && VALID.includes(v)) return v;
  } catch { /* ignore */ }
  return "system"; // default: follow the OS appearance
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
}

function syncRadios(theme) {
  for (const r of themeRadios) r.checked = r.value === theme;
}

function setTheme(theme, { persist = true } = {}) {
  applyTheme(theme);
  refreshMascotTheme(); // swap the mascot art to the matching variant
  syncRadios(theme);
  if (persist) {
    try { localStorage.setItem(THEME_KEY, theme); } catch { /* ignore */ }
  }
}

function setLang(lang, { persist = true } = {}) {
  if (!LANGUAGES.includes(lang)) lang = "en";
  applyLanguage(lang);
  for (const r of langRadios) r.checked = r.value === lang;
  // Re-render the dynamic strings stored as key+args (status bar, file status,
  // LLM status, TTS status, transcript placeholder) and the transcribe button label.
  refreshDynamicStrings();
  refreshTranscribeBtn();
  refreshLlmStatus();
  refreshLlmLanguageOptions();
  refreshTtsStatus();
  if (persist) {
    try { localStorage.setItem(LANG_KEY, lang); } catch { /* ignore */ }
  }
}

// --- modal open / close ---------------------------------------------------
function isOpen() { return !settingsModal.hidden; }

function openModal() {
  settingsModal.hidden = false;
  // next frame so the opacity transition runs from 0 -> 1
  requestAnimationFrame(() => settingsModal.classList.add("open"));
  settingsBtn.classList.add("active");
}

function closeModal() {
  settingsModal.classList.remove("open");
  settingsBtn.classList.remove("active");
  // let the fade-out finish before hiding (guard against a reopen in between)
  setTimeout(() => {
    if (!settingsModal.classList.contains("open")) settingsModal.hidden = true;
  }, 200);
}

function toggleModal() { isOpen() ? closeModal() : openModal(); }

// --- wiring -----------------------------------------------------------------
settingsBtn.addEventListener("click", toggleModal);
settingsCloseBtn.addEventListener("click", closeModal);

// click on the backdrop (not the card) dismisses
settingsModal.addEventListener("click", (e) => {
  if (e.target === settingsModal) closeModal();
});

// Escape dismisses
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && isOpen()) closeModal();
});

// radio change: apply immediately + persist
for (const r of themeRadios) {
  r.addEventListener("change", () => setTheme(r.value));
}
for (const r of langRadios) {
  r.addEventListener("change", () => setLang(r.value));
}

// initial state: apply the saved theme (default system) without persisting.
// The saved language is applied by i18n-init.js (imported first in app.js),
// so it is not re-applied here — only the theme needs this.
setTheme(savedTheme(), { persist: false });
