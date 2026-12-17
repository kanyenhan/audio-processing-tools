// Guarded localStorage helpers.  Private-mode and strict browsers can throw
// on every storage access, so all reads/writes go through these wrappers
// instead of scattered try/catch blocks in each feature module.

export function load(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}

export function save(key, value) {
  try { localStorage.setItem(key, value); } catch { /* ignore */ }
}

// Like load(), but falls back when the stored value isn't one of `allowed`
// (e.g. a theme or language setting edited by hand or left over from an
// older version).
export function loadOneOf(key, allowed, fallback) {
  const v = load(key);
  if (v && allowed.includes(v)) return v;
  return fallback;
}