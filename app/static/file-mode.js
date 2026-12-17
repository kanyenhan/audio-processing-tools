// File mode: transcribe (and translate) an audio file, either referenced
// by a typed path or picked via Browse (uploaded to the app first).  The
// app decodes it server-side and streams the result back through the same
// per-utterance pipeline as live mode.

import {
  state,
  modelSelect,
  langSelect,
  translateChk,
  modeLiveBtn,
  modeFileBtn,
  livePanel,
  filePanel,
  transcribePanel,
  filePathEl,
  fileInput,
  browseBtn,
  transcribeBtn,
  fileStopBtn,
} from "./state.js";
import { log, playMascotDone, resetTranscript, setFileStatus, setStatus, setMascotActive } from "./ui.js";
import { ensureWsOpen, resolveConnected, sendCmd, sendCmdIfOpen } from "./ws.js";
import { stopAll } from "./live-mode.js";
import { showToast } from "./toast.js";
import { t } from "./i18n.js";

let selectedFile = null; // File object picked via Browse
// Bumped on every start/stop so a startFileTranscript still awaiting
// upload/connection can detect it was superseded and bail out.
let fileRunId = 0;

export function setBusyControls(busy) {
  state.fileBusy = busy;
  modelSelect.disabled = busy;
  langSelect.disabled = busy;
  transcribeBtn.disabled = busy;
  fileStopBtn.disabled = !busy;
  browseBtn.disabled = busy;
  filePathEl.disabled = busy;
  transcribeBtn.textContent = t(busy ? "btn_processing" : "btn_transcribe");
}

export function refreshTranscribeBtn() {
  transcribeBtn.textContent = t(state.fileBusy ? "btn_processing" : "btn_transcribe");
}

async function startFileTranscript() {
  if (state.fileBusy) return;
  const runId = ++fileRunId;
  let path = filePathEl.value.trim();
  let filename = path ? path.split("/").pop() : null;

  if (!path && !selectedFile) {
    setFileStatus("file_status_enter", "warn");
    return;
  }

  setBusyControls(true);
  setMascotActive(true); // GIF while processing
  setStatus("connecting", "status_connecting");

  try {
    // Browse-picked files are uploaded to the app first; the server then
    // processes the temp path exactly like a typed one.
    if (selectedFile) {
      setFileStatus("file_status_uploading", "", { name: selectedFile.name });
      const form = new FormData();
      form.append("file", selectedFile);
      const res = await fetch("/api/upload", { method: "POST", body: form });
      if (!res.ok) throw new Error(`Upload failed (HTTP ${res.status})`);
      const uploaded = await res.json();
      if (runId !== fileRunId) return; // stopped while uploading
      path = uploaded.path;
      filename = uploaded.filename;
    }

    await ensureWsOpen();
    if (runId !== fileRunId) return; // stopped while connecting
    const connected = new Promise((resolve) => { state.connectedWaiter = resolve; });
    sendCmd({
      type: "start",
      model: modelSelect.value,
      language: langSelect.value,
      translate: translateChk.checked,
    });
    await connected;
    if (runId !== fileRunId || !state.fileBusy) return; // stopped or errored; already handled

    showToast(t("toast_transcribing", { filename }), "start");

    // Each file renders as fresh continuous paragraphs.
    resetTranscript();
    setFileStatus("file_status_transcribing", "", { filename });
    sendCmd({ type: "file", path, filename });
    log(t("log_submitting", { filename, model: modelSelect.value, translate: translateChk.checked }));
  } catch (err) {
    log(t("log_file_failed", { error: err.message }), "err");
    setStatus("error", "status_error");
    setBusyControls(false);
    setMascotActive(false);
    setFileStatus("file_status_failed", "warn");
    sendCmdIfOpen({ type: "stop" });
  }
}

function setMode(mode) {
  if (mode === state.appMode) return;
  if (state.fileBusy) {
    setFileStatus("file_status_wait", "warn");
    return;
  }
  const isLive = mode === "live";
  state.appMode = mode;
  livePanel.hidden = !isLive;
  filePanel.hidden = isLive;
  transcribePanel.hidden = isLive;
  modeLiveBtn.classList.toggle("active", isLive);
  modeFileBtn.classList.toggle("active", !isLive);
  if (isLive) {
    // Leaving file mode: drop the picked/typed file.
    fileInput.value = "";
    selectedFile = null;
    filePathEl.value = "";
    transcribeBtn.disabled = true;
    fileStopBtn.disabled = true;
    setFileStatus("");
  } else if (state.running) {
    // A live mic session can't share the session with a file run.
    stopAll(undefined);
  }
}

modeLiveBtn.addEventListener("click", () => setMode("live"));
modeFileBtn.addEventListener("click", () => setMode("file"));
browseBtn.addEventListener("click", () => { if (!state.fileBusy) fileInput.click(); });
fileInput.addEventListener("change", () => {
  selectedFile = fileInput.files[0] || null;
  if (selectedFile) {
    filePathEl.value = selectedFile.name;
    transcribeBtn.disabled = false;
  } else {
    transcribeBtn.disabled = !filePathEl.value.trim();
  }
});
filePathEl.addEventListener("input", () => {
  // Typing a path supersedes a browsed file (and vice versa).
  selectedFile = null;
  fileInput.value = "";
  transcribeBtn.disabled = state.fileBusy || !filePathEl.value.trim();
});
// Immediate stop for file mode: cancels the in-progress transcription on
// the server (the same {type:"stop"} command live mode uses) and resets
// the UI.  Mirrors live-mode's stopAll for a clean stop.
function stopFileTranscript() {
  if (!state.fileBusy) return;
  fileRunId++; // invalidate any in-flight startFileTranscript
  state.fileBusy = false;
  setBusyControls(false);
  // Release a startFileTranscript still awaiting "connected" so it can
  // see it was invalidated and bail out instead of hanging forever.
  resolveConnected();
  sendCmdIfOpen({ type: "stop" });
  setStatus("idle", "status_idle");
  playMascotDone();
  showToast(t("toast_stopped"), "stop");
  setFileStatus("file_status_stopped", "warn");
}

transcribeBtn.addEventListener("click", startFileTranscript);
fileStopBtn.addEventListener("click", stopFileTranscript);
