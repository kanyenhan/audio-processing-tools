// Transcript / log / status rendering + the transcript header controls
// (font size, meta toggle, export).  Pure DOM helpers: no websocket or
// audio knowledge here.

import {
  transcriptEl,
  statusDot,
  statusText,
  mascotEl,
  logEl,
  clearBtn,
  fontIncBtn,
  fontDecBtn,
  metaToggleChk,
  exportBtn,
  fileStatusEl,
  state,
} from "./state.js";
import { t, isKnownKey } from "./i18n.js";

// ---------- logging / status ----------

export function log(message, cls = "") {
  const line = document.createElement("div");
  if (cls) line.className = cls;
  const ts = new Date().toLocaleTimeString();
  line.textContent = `[${ts}] ${message}`;
  logEl.appendChild(line);
  while (logEl.children.length > 60) logEl.removeChild(logEl.firstChild);
  logEl.scrollTop = logEl.scrollHeight;
}

export function setStatus(level, textOrKey, args) {
  const key = isKnownKey(textOrKey) ? textOrKey : null;
  state.lastStatus = { level, key, literal: key ? null : textOrKey, args: args || {} };
  statusDot.className = `dot ${level}`;
  statusText.textContent = key ? t(key, args) : textOrKey;
}

// ---------- transcript rendering ----------

export function textOf(msg) {
  return msg.text ?? msg.transcript ?? msg.message ?? null;
}

export function formatSeconds(value) {
  return `${(Math.round(value * 10) / 10).toFixed(1)}s`;
}

function segmentMeta(msg) {
  // "[19:46:15] en · 6.5s audio · VAD −1.4s"
  const bits = [];
  if (msg.ts) bits.push(new Date(msg.ts).toLocaleTimeString());
  const lang = msg.language || "auto";
  bits.push(lang);
  if (typeof msg.duration === "number") bits.push(`${formatSeconds(msg.duration)} ${t("meta_audio")}`);
  if (typeof msg.vad_removed === "number" && msg.vad_removed > 0) {
    bits.push(`VAD −${formatSeconds(msg.vad_removed)}`);
  }
  return `[${bits.join(" · ")}]`;
}

let partialEl = null;

export function appendTranscript(msg) {
  const text = textOf(msg);
  if (text === null || text === undefined || text === "") return;

  const isPartial = msg.partial === true || msg.is_final === false;
  if (isPartial) {
    if (!partialEl) {
      partialEl = document.createElement("span");
      partialEl.className = "partial";
      transcriptEl.appendChild(partialEl);
    }
    partialEl.textContent = text;
  } else {
    // Each completed utterance is its own paragraph on a new line.
    if (partialEl) {
      partialEl.remove();
      partialEl = null;
    }
    if (state.appMode === "file") {
      // File mode: one continuous paragraph, no per-utterance timestamps.
      appendFileText(text);
    } else {
      if (transcriptEl.firstElementChild?.classList.contains("muted")) {
        transcriptEl.innerHTML = "";
      }
      const seg = document.createElement("div");
      seg.className = "segment";
      // Translation follow-up messages match their segment on this ts.
      if (msg.ts) seg.dataset.ts = msg.ts;
      const meta = document.createElement("span");
      meta.className = "meta";
      meta.textContent = segmentMeta(msg);
      seg.appendChild(meta);
      seg.appendChild(document.createTextNode(` ${text.trim()}`));
      transcriptEl.appendChild(seg);
    }
  }
  pinLlmOutput();
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
  refreshExportBtn();
}

// Keep the LLM result (if any) pinned directly below the newest transcript
// content — new segments/paragraphs are appended after it as they arrive.
function pinLlmOutput() {
  if (state.llmOutputEl && state.llmOutputEl.parentNode === transcriptEl) {
    transcriptEl.appendChild(state.llmOutputEl);
  }
}

// ---------- file-mode rendering (continuous paragraphs) ----------

// Text that ends in CJK (incl. CJK/full-width punctuation) — join without a
// space so Chinese output reads as one flowing paragraph.
const CJK_TAIL = /[\u2E80-\u9FFF\uF900-\uFAFF\u3000-\u303F\uFF00-\uFFEF]$/;

let fileTextEl = null;
let fileTrEl = null;

export function appendFileText(text) {
  if (!fileTextEl) {
    if (transcriptEl.firstElementChild?.classList.contains("muted")) {
      transcriptEl.innerHTML = "";
    }
    fileTextEl = document.createElement("div");
    fileTextEl.className = "file-paragraph";
    transcriptEl.appendChild(fileTextEl);
  }
  const prev = fileTextEl.textContent;
  const sep = prev && !CJK_TAIL.test(prev) ? " " : "";
  fileTextEl.textContent = prev ? prev + sep + text.trim() : text.trim();
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
  refreshExportBtn();
}

export function appendFileTranslation(text) {
  if (!fileTextEl) return; // transcript was cleared in the meantime
  if (!fileTrEl) {
    fileTrEl = document.createElement("div");
    fileTrEl.className = "file-translation";
    transcriptEl.appendChild(fileTrEl);
  }
  fileTrEl.textContent += (fileTrEl.textContent ? " " : "") + text;
  pinLlmOutput();
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
  refreshExportBtn();
}

// ---------- file-mode end-of-transcription summary line ----------

let fileSummaryEl = null;
let fileSummaryStats = null; // last file_done payload, for language-switch re-render

// "128 words · transcription time 3.4s · VAD filtered 1.8s" — the VAD part
// only appears when the filter actually dropped audio.
export function fileSummaryText(msg) {
  const parts = [t("summary_words", { count: msg.words })];
  parts.push(t("summary_transcribe_time", { time: formatSeconds(msg.transcribe_s) }));
  if (typeof msg.vad_removed_s === "number" && msg.vad_removed_s > 0) {
    parts.push(t("summary_vad_filtered", { vad: formatSeconds(msg.vad_removed_s) }));
  }
  return parts.join(" · ");
}

// Appended as the last child of the transcript when a file run finishes, so
// it reads as the closing line of the transcription.  Excluded from the
// export (it is metadata, not transcript text — see transcriptIsEmpty and
// the export loop below) and cleared by resetTranscript like everything else.
export function appendFileSummary(msg) {
  fileSummaryStats = msg;
  fileSummaryEl = document.createElement("div");
  fileSummaryEl.className = "file-summary";
  fileSummaryEl.textContent = fileSummaryText(msg);
  transcriptEl.appendChild(fileSummaryEl);
  transcriptEl.scrollTop = transcriptEl.scrollHeight;
  refreshExportBtn();
}

export function setFileStatus(textOrKey, cls, args) {
  const key = isKnownKey(textOrKey) ? textOrKey : null;
  state.lastFileStatus = { key, literal: key ? null : textOrKey, cls: cls || "", args: args || {} };
  fileStatusEl.textContent = key ? t(key, args) : (textOrKey || "");
  fileStatusEl.className = `file-status ${cls || ""}`.trim();
}

export function resetTranscript() {
  partialEl = null;
  fileTextEl = null;
  fileTrEl = null;
  fileSummaryEl = null;
  fileSummaryStats = null;
  transcriptEl.innerHTML = "";
  const span = document.createElement("span");
  span.className = "muted";
  span.textContent = t("transcript_empty");
  transcriptEl.appendChild(span);
  refreshExportBtn();
}

clearBtn.addEventListener("click", resetTranscript);

// ---------- transcript font size (−/+ pill in the transcript header) ----------
// All transcript font sizes derive from the --transcript-size CSS variable
// (see css/transcript.css), so adjusting it scales the whole panel
// proportionally.
const FONT_MIN_PX = 12;
const FONT_MAX_PX = 28;
const FONT_STEP_PX = 2;
let transcriptFontPx = 16; // matches the CSS default

function applyTranscriptFont() {
  document.documentElement.style.setProperty(
    "--transcript-size",
    `${transcriptFontPx}px`,
  );
  fontDecBtn.disabled = transcriptFontPx <= FONT_MIN_PX;
  fontIncBtn.disabled = transcriptFontPx >= FONT_MAX_PX;
}

fontDecBtn.addEventListener("click", () => {
  transcriptFontPx = Math.max(FONT_MIN_PX, transcriptFontPx - FONT_STEP_PX);
  applyTranscriptFont();
});

fontIncBtn.addEventListener("click", () => {
  transcriptFontPx = Math.min(FONT_MAX_PX, transcriptFontPx + FONT_STEP_PX);
  applyTranscriptFont();
});

applyTranscriptFont();

// ---------- per-segment meta line (timestamp · language · length · VAD) ----------
// The "Timestamps" switch in the transcript header toggles it.  When off, the
// transcript shows only the transcribed text: the .meta spans keep being
// created (so flipping back on restores the info for old segments too) but
// the body class below hides them via CSS.  Export picks this up for free —
// innerText skips display:none nodes, so a saved .txt then contains just the
// text.  The choice persists in localStorage like the other view settings.
const META_KEY = "whisper-live.meta-hidden";
let metaHidden = false;
try {
  metaHidden = localStorage.getItem(META_KEY) === "1";
} catch { /* ignore */ }

function applyMetaToggle() {
  document.body.classList.toggle("transcript-meta-hidden", metaHidden);
  metaToggleChk.checked = !metaHidden;
}

metaToggleChk.addEventListener("change", () => {
  metaHidden = !metaToggleChk.checked;
  try {
    localStorage.setItem(META_KEY, metaHidden ? "1" : "0");
  } catch { /* ignore */ }
  applyMetaToggle();
});

applyMetaToggle();

// ---------- transcript export ----------

function transcriptIsEmpty() {
  // Only the empty-state placeholder, the in-flight partial, the file-mode
  // summary line, and/or the LLM result block (post-processing, not
  // transcription) remain.
  return [...transcriptEl.children].every(
    (n) =>
      n.classList.contains("partial") ||
      n.classList.contains("muted") ||
      n.classList.contains("file-summary") ||
      n.classList.contains("llm-output"),
  );
}

export function refreshExportBtn() {
  exportBtn.disabled = transcriptIsEmpty();
}
refreshExportBtn();

// Re-render the dynamic strings that are stored as key+args (status bar, file
// status) and the empty-state placeholder — called when the interface language
// changes. Server-sent literal text is re-rendered as-is (stays in English).
export function refreshDynamicStrings() {
  const s = state.lastStatus;
  if (s) {
    statusDot.className = `dot ${s.level}`;
    statusText.textContent = s.key ? t(s.key, s.args) : (s.literal || "");
  }
  const f = state.lastFileStatus;
  if (f) {
    fileStatusEl.textContent = f.key ? t(f.key, f.args) : (f.literal || "");
    fileStatusEl.className = `file-status ${f.cls || ""}`.trim();
  }
  if (fileSummaryEl) fileSummaryEl.textContent = fileSummaryText(fileSummaryStats);
  if (transcriptIsEmpty()) {
    transcriptEl.innerHTML = "";
    const span = document.createElement("span");
    span.className = "muted";
    span.textContent = t("transcript_empty");
    transcriptEl.appendChild(span);
  }
}

exportBtn.addEventListener("click", () => {
  const parts = [];
  for (const node of transcriptEl.children) {
    // Skip the empty-state placeholder, the tentative in-flight line, the
    // file-mode summary line, and the LLM result (the export stays the
    // transcription itself).
    if (
      node.classList.contains("partial") ||
      node.classList.contains("muted") ||
      node.classList.contains("file-summary") ||
      node.classList.contains("llm-output")
    ) continue;
    const text = node.innerText.trim().split("\n").map((l) => l.trim()).join("\n");
    if (text) parts.push(text);
  }
  const content = parts.join("\n\n");
  if (!content) {
    log(t("log_export_empty"), "warn");
    return;
  }
  const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const filename = `transcript-${stamp}.txt`;
  const url = URL.createObjectURL(
    new Blob([content + "\n"], { type: "text/plain;charset=utf-8" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a); // required for Firefox
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  log(t("log_exported", { filename }));
});

// ---------- mascot art (left gutter) ----------
// Static idle PNG at rest; while a transcription is in flight (live mic or
// file processing) the src swaps to the looping active GIF; when a run stops
// (live) or finishes (file) the src swaps to the done GIF, which plays
// exactly once and then falls back to the idle PNG.  Browsers loop GIFs
// natively and expose no "ended" event, so the one-shot is driven by a timer
// matching the done GIF's total playback (30 frames × 100ms — keep in sync
// if the asset changes).  The call sites (live-mode.js, file-mode.js, ws.js)
// just pick the state at their start/stop points.
//
// The art is theme-aware: each state has a dark and a light variant, picked
// from the effective theme (the data-theme attribute on <html>; "system"
// resolves via prefers-color-scheme).  refreshMascotTheme() re-applies the
// current state with the new theme's src — called on theme change and when
// the OS appearance flips while in "system" mode.
const MASCOT_DONE_MS = 3000; // one full playback of the done GIF
const MASCOT_SRC = {
  dark: {
    idle: "/static/assets/mascot-dark.png",
    active: "/static/assets/mascot-active-dark.gif",
    done: "/static/assets/mascot-done-dark.gif",
  },
  light: {
    idle: "/static/assets/mascot-light.jpeg",
    active: "/static/assets/mascot-active-light.gif",
    done: "/static/assets/mascot-done-light.gif",
  },
};

function isLightTheme() {
  const attr = document.documentElement.getAttribute("data-theme");
  if (attr === "light") return true;
  if (attr === "dark") return false;
  // "system" (or unset): follow the OS appearance.
  return window.matchMedia("(prefers-color-scheme: light)").matches;
}

function mascotSrc(kind) {
  return MASCOT_SRC[isLightTheme() ? "light" : "dark"][kind];
}

// Preload both themes' animated versions so they start on the first frame of
// activity (or celebration), not after a fetch — and so switching themes
// mid-run doesn't flash an unloaded GIF.
for (const theme of ["dark", "light"]) {
  new Image().src = MASCOT_SRC[theme].active;
  new Image().src = MASCOT_SRC[theme].done;
}

let mascotDoneTimer = null; // pending fall-back from the done GIF to idle
let currentMascotKind = "idle"; // which state the art is currently showing

function setMascotSrc(kind) {
  currentMascotKind = kind;
  const src = mascotSrc(kind);
  if (mascotEl.getAttribute("src") !== src) mascotEl.setAttribute("src", src);
}

function cancelMascotDone() {
  if (mascotDoneTimer) {
    clearTimeout(mascotDoneTimer);
    mascotDoneTimer = null;
  }
}

export function setMascotActive(active) {
  // A new run (or a failure reset) supersedes a one-shot done playback.
  cancelMascotDone();
  setMascotSrc(active ? "active" : "idle");
}

// One-shot: play the done GIF once, then fall back to the idle PNG.
// A second call while it is already playing is a no-op, so the in-flight
// timer remains the only path back to idle.
export function playMascotDone() {
  if (currentMascotKind === "done") return;
  cancelMascotDone();
  setMascotSrc("done");
  mascotDoneTimer = setTimeout(() => {
    mascotDoneTimer = null;
    setMascotSrc("idle");
  }, MASCOT_DONE_MS);
}

// Re-apply the current state with the new theme's src.  Called on theme
// change (settings.js) and when the OS appearance flips while in "system"
// mode.  No-op when the effective theme didn't change.
export function refreshMascotTheme() {
  setMascotSrc(currentMascotKind);
}

window.matchMedia("(prefers-color-scheme: light)").addEventListener(
  "change",
  refreshMascotTheme,
);

// Apply the correct theme's art on load (the static HTML ships the dark
// default; this swaps it before first paint when the saved theme is light).
refreshMascotTheme();

