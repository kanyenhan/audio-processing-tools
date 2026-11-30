// Settings modal — gear button in the header + theme picker (Dark / Light /
// System Default).  Pure DOM/localStorage: no websocket or audio knowledge.
// The theme itself is applied via the data-theme attribute on <html>; base.css
// maps that to the palette (dark is :root's default, light + system via
// media queries).  "System Default" needs no JS listener — the CSS follows
// prefers-color-scheme natively.

import { settingsBtn, settingsModal, settingsCloseBtn, themeRadios } from "./state.js";

const THEME_KEY = "whisper-live.theme";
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
  syncRadios(theme);
  if (persist) {
    try { localStorage.setItem(THEME_KEY, theme); } catch { /* ignore */ }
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

// initial state: apply the saved choice (default system) without persisting
setTheme(savedTheme(), { persist: false });
