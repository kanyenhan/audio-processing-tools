// Interface language (i18n) — English default, Traditional Chinese second.
// One dictionary per language in ./i18n/*.js; t() resolves keys with
// {placeholder} substitution and falls back to English for missing keys.

import en from "./i18n/en.js";
import zhTW from "./i18n/zh-TW.js";

export const LANGUAGES = ["en", "zh-TW"];
const DICTS = { en, "zh-TW": zhTW };
const KEYS = new Set(Object.keys(en));

let currentLang = "en";

export function getLang() { return currentLang; }

// True when `s` is a known i18n key (used to distinguish keys from literal
// text in setStatus/setFileStatus/setLlmStatus — server-sent messages are
// literal text and never look like keys).
export function isKnownKey(s) { return typeof s === "string" && KEYS.has(s); }

export function t(key, args) {
  const dict = DICTS[currentLang] || en;
  let str = (dict && dict[key]) ?? en[key] ?? key;
  if (args) {
    for (const [k, v] of Object.entries(args)) {
      // An arg value that is itself a known i18n key resolves recursively, so
      // e.g. a verb stored as "llm_verb_summarize" re-translates on switch.
      const resolved = isKnownKey(v) ? t(v) : v;
      str = str.replaceAll(`{${k}}`, String(resolved));
    }
  }
  return str;
}

// Apply a language: set <html lang> and re-render every static string via the
// data-i18n* attributes. Dynamic strings (status bar, file status, LLM
// status, transcript placeholder) are re-rendered by their own refreshers.
export function applyLanguage(lang) {
  if (!DICTS[lang]) lang = "en";
  currentLang = lang;
  document.documentElement.lang = lang;

  for (const el of document.querySelectorAll("[data-i18n]")) {
    el.textContent = t(el.dataset.i18n);
  }
  for (const el of document.querySelectorAll("[data-i18n-title]")) {
    el.setAttribute("title", t(el.dataset.i18nTitle));
  }
  for (const el of document.querySelectorAll("[data-i18n-placeholder]")) {
    el.setAttribute("placeholder", t(el.dataset.i18nPlaceholder));
  }
  for (const el of document.querySelectorAll("[data-i18n-aria-label]")) {
    el.setAttribute("aria-label", t(el.dataset.i18nAriaLabel));
  }
  for (const el of document.querySelectorAll("[data-i18n-alt]")) {
    el.setAttribute("alt", t(el.dataset.i18nAlt));
  }
}
