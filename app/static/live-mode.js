// Live (mic) mode: start/stop the mic session and the relay
// "start"/"stop" control messages.

import {
  state,
  startBtn,
  stopBtn,
  modelSelect,
  langSelect,
  translateChk,
} from "./state.js";
import { log, setStatus, setMascotActive, playMascotDone } from "./ui.js";
import { ensureWsOpen, sendCmd, sendCmdIfOpen } from "./ws.js";
import { startAudio, stopAudio } from "./audio.js";
import { setBusyControls } from "./file-mode.js";
import { showToast } from "./toast.js";
import { t } from "./i18n.js";

async function start() {
  if (state.running) return;
  const model = modelSelect.value;
  const language = langSelect.value;
  const translate = translateChk.checked;

  startBtn.disabled = true;
  modelSelect.disabled = true;
  langSelect.disabled = true;
  // translateChk stays enabled: it can be toggled mid-session.
  setStatus("connecting", "status_connecting");

  // Wait for the socket to open before sending the start command.
  await ensureWsOpen();

  sendCmd({ type: "start", model, language, translate });

  try {
    await startAudio();
    state.running = true;
    showToast(t("toast_started"), "start");
    stopBtn.disabled = false;
    setMascotActive(true); // GIF while transcribing
    // Status flips to "recording" when the local model is ready;
    // otherwise an error (or loading_model) arrives.
  } catch (err) {
    log(t("log_mic_failed", { error: err.message }), "err");
    setStatus("error", "status_microphone_error");
    startBtn.disabled = false;
    modelSelect.disabled = false;
    langSelect.disabled = false;
  }
}

export function stopAll(reason) {
  const wasRunning = state.running;
  stopAudio();
  if (reason) setMascotActive(false); // failure: straight back to the idle PNG
  else playMascotDone();              // clean stop: one-shot done GIF, then idle
  if (wasRunning) {
    sendCmdIfOpen({ type: "stop" });
  } else if (reason && state.localWs && state.localWs.readyState === WebSocket.OPEN) {
    // Whisper died mid-session: tell the backend to reset.
    sendCmd({ type: "stop" });
  }
  if (!reason) {
    setStatus("idle", "status_idle");
    if (wasRunning) showToast(t("toast_stopped"), "stop");
  }
  startBtn.disabled = false;
  modelSelect.disabled = false;
  langSelect.disabled = false;
  stopBtn.disabled = true;
  setBusyControls(false); // also resets file-mode busy state
}

startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", () => {
  stopAll(undefined);
  // stopAll only sends "stop" for live runs; send it anyway so a
  // file-mode run is released too (a no-op when no session is open).
  sendCmdIfOpen({ type: "stop" });
});
translateChk.addEventListener("change", () => {
  // Toggle mid-session: applies to segments from now on.
  if (state.localWs && state.localWs.readyState === WebSocket.OPEN) {
    sendCmd({ type: "set_translate", translate: translateChk.checked });
    log(t(translateChk.checked ? "log_translation_enabled" : "log_translation_disabled"));
  }
});
