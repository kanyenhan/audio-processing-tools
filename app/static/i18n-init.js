// Apply the saved interface language on load (side-effect import).  Imported
// first in app.js so every module that renders at load time (LLM language
// options, status bar) uses the saved language from the start.  Does NOT
// persist — it just applies what is already stored (default "en").

import { applyLanguage, LANGUAGES } from "./i18n.js";
import { langRadios } from "./state.js";

const LANG_KEY = "whisper-live.lang";

function savedLang() {
  try {
    const v = localStorage.getItem(LANG_KEY);
    if (v && LANGUAGES.includes(v)) return v;
  } catch { /* ignore */ }
  return "en"; // default: English
}

const lang = savedLang();
applyLanguage(lang);
for (const r of langRadios) r.checked = r.value === lang;
