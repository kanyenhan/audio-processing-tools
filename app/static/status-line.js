// The text-only status slots used by file mode, the LLM panel and the TTS
// section (all share the .file-status styling).  Each slot remembers its last
// message (i18n key + args, or literal server text) so an interface-language
// switch can re-render it — one factory replaces three near-identical
// set/refresh pairs.  The header status bar (dot + text) stays in ui.js: it
// carries a level class, not just text.

import { t, isKnownKey } from "./i18n.js";

const lines = []; // refresh callbacks, one per registered slot

export function createStatusLine(el) {
  let last = null; // { key|null, literal, cls, args }

  function render() {
    if (!last) return;
    el.textContent = last.key ? t(last.key, last.args) : (last.literal || "");
    el.className = `file-status ${last.cls}`.trim();
  }

  lines.push(render);

  return {
    set(textOrKey, cls, args) {
      const key = isKnownKey(textOrKey) ? textOrKey : null;
      last = { key, literal: key ? null : textOrKey, cls: cls || "", args: args || {} };
      render();
    },
    refresh: render,
  };
}

// Re-render every registered slot in the current interface language — called
// by settings.js on a language switch.
export function refreshStatusLines() {
  for (const render of lines) render();
}