// On-page toast notifications (start / stop transcription).  Pure DOM: no
// websocket or audio knowledge here.  Toasts stack in #toast-container,
// auto-dismiss after a few seconds, and can be dismissed by clicking.

import { toastContainer } from "./state.js";

const MAX_TOASTS = 3;         // oldest are dropped beyond this
const AUTO_DISMISS_MS = 3500; // how long a toast stays visible
const EXIT_MS = 300;          // must match the CSS exit transition

export function showToast(message, type = "info") {
  // Cap the stack: drop the oldest toasts first.
  while (toastContainer.children.length >= MAX_TOASTS) {
    toastContainer.firstChild.remove();
  }

  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  const dot = document.createElement("span");
  dot.className = "toast-dot";
  const text = document.createElement("span");
  text.className = "toast-text";
  text.textContent = message;
  toast.appendChild(dot);
  toast.appendChild(text);
  toastContainer.appendChild(toast);

  // Force a reflow so the enter transition runs from its initial state.
  void toast.offsetWidth;
  toast.classList.add("visible");

  let dismissed = false;
  const dismiss = () => {
    if (dismissed) return;
    dismissed = true;
    toast.classList.remove("visible");
    setTimeout(() => toast.remove(), EXIT_MS);
  };

  const timer = setTimeout(dismiss, AUTO_DISMISS_MS);
  // Clicking a toast dismisses it immediately.
  toast.addEventListener("click", () => {
    clearTimeout(timer);
    dismiss();
  });
}
