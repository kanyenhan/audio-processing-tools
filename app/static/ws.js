// Local websocket (browser <-> FastAPI app): connection lifecycle with
// auto-reconnect, plus dispatch of the server messages to the right
// feature module.

import { state, transcriptEl } from "./state.js";
import {
  appendTranscript,
  appendFileTranslation,
  appendFileSummary,
  formatSeconds,
  log,
  setFileStatus,
  playMascotDone,
  setStatus,
} from "./ui.js";
import { stopAll } from "./live-mode.js";
import { setBusyControls } from "./file-mode.js";
import { stopAudio } from "./audio.js";
import { showToast } from "./toast.js";
import { t } from "./i18n.js";

export function resolveConnected() {
  if (state.connectedWaiter) {
    const w = state.connectedWaiter;
    state.connectedWaiter = null;
    w();
  }
}

export function connectLocalWs() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  state.localWs = new WebSocket(`${proto}://${location.host}/ws`);
  state.localWs.binaryType = "arraybuffer";

  state.localWs.onopen = () => log(t("log_connected"));
  state.localWs.onclose = () => {
    if (state.running) stopAudio();
    if (state.userQuit) {
      // The app is shutting down (Quit button) — don't reconnect or we
      // would spam the dead port forever.
      setStatus("idle", "status_app_stopped");
      log(t("log_app_stopped_no_reconnect"));
      return;
    }
    log(t("log_reconnecting"), "warn");
    setTimeout(() => {
      const ws = state.localWs;
      if (!ws || ws.readyState > 1) connectLocalWs();
    }, 2000);
  };
  state.localWs.onerror = () => log(t("log_relay_error"), "err");
  state.localWs.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      handleServerMessage(msg);
    }
  };
}

export function handleServerMessage(msg) {
  switch (msg.type) {
    case "status":
      if (msg.status === "connected") {
        resolveConnected();
        if (state.appMode === "file") {
          setStatus("connecting", "status_model_ready");
        } else {
          setStatus("recording", "status_recording", { url: msg.url });
        }
        log(t("log_transcribing_local", { url: msg.url }));
      } else if (msg.status === "processing_file") {
        setStatus("recording", msg.message || "status_processing_file");
        if (msg.message) setFileStatus(msg.message);
      } else if (msg.status === "loading_model") {
        setStatus("connecting", msg.message || "status_loading_model");
        log(t("log_model_not_loaded", { model: msg.model, message: msg.message || "log_downloading" }));
      } else if (msg.status === "disconnected") {
        setStatus("error", "status_whisper_disconnected");
        log(msg.message || t("status_whisper_disconnected"), "err");
        stopAll(msg.message || t("status_whisper_disconnected"));
      } else if (msg.status === "idle") {
        setStatus("idle", "status_idle");
        log(t("log_stopped"));
      }
      break;
    case "error":
      resolveConnected();
      setStatus("error", "status_error");
      log(msg.message, "err");
      stopAll(msg.message);
      break;
    case "warning":
      log(msg.message, "warn");
      // Surface actionable warnings (e.g. model cannot translate) in the
      // status bar, not just the log.
      setStatus("connecting", msg.message);
      break;
    case "translation":
      if (msg.text) {
        if (state.appMode === "file") {
          // File mode: accumulate into one continuous translation paragraph
          // (arrival order equals segment order).
          appendFileTranslation(msg.text.trim());
        } else {
          // Follow-up to a segment message (matched by ts): append the
          // English translation under that segment in place.  Silently
          // ignored if the user cleared the transcript in the meantime.
          if (msg.ts) {
            const seg = transcriptEl.querySelector(`.segment[data-ts="${msg.ts}"]`);
            if (seg) {
              const tr = document.createElement("div");
              tr.className = "translation";
              tr.textContent = msg.text.trim();
              seg.appendChild(tr);
              transcriptEl.scrollTop = transcriptEl.scrollHeight;
            }
          }
        }
      }
      break;
    case "file_done":
      setBusyControls(false);
      playMascotDone(); // one-shot done GIF, then back to the idle PNG
      setStatus("idle", "status_idle");
      showToast(t("toast_finished", { filename: msg.filename }), "stop");
      setFileStatus("file_done_status", "", { filename: msg.filename, segments: msg.segments, duration: formatSeconds(msg.duration_s) });
      appendFileSummary(msg);
      log(t("log_file_done", { filename: msg.filename, segments: msg.segments, duration_s: msg.duration_s }));
      break;
    default:
      // Transcript relayed from the whisper server (tolerant parsing).
      appendTranscript(msg);
  }
}

export function sendCmd(obj) {
  state.localWs.send(JSON.stringify(obj));
}

export function sendCmdIfOpen(obj) {
  const ws = state.localWs;
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

export function ensureWsOpen() {
  return new Promise((resolve) => {
    if (state.localWs && state.localWs.readyState === WebSocket.OPEN) return resolve();
    connectLocalWs();
    const check = () => {
      if (state.localWs && state.localWs.readyState === WebSocket.OPEN) resolve();
      else setTimeout(check, 100);
    };
    check();
  });
}
