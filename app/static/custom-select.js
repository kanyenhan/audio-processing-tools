// Custom dropdown component — replaces the OS-rendered native <select> with a
// styled button + listbox so the open list can be large and touch-friendly.
// The native <select> is kept in the DOM (visually hidden) as the source of
// truth: value, disabled state and change events all still work exactly as
// before — the custom UI just renders it.  Any code that reads .value or
// listens for "change" on the select keeps working unchanged.

const openWrappers = new Set();

function closeWrapper(wrapper) {
  wrapper.classList.remove("open");
  const list = wrapper.querySelector(".custom-select-list");
  const btn = wrapper.querySelector(".custom-select-btn");
  if (list) list.hidden = true;
  if (btn) btn.setAttribute("aria-expanded", "false");
  openWrappers.delete(wrapper);
}

function closeAllExcept(except) {
  for (const w of [...openWrappers]) if (w !== except) closeWrapper(w);
}

function initSelect(select) {
  if (select.dataset.customInit === "1") return;
  select.dataset.customInit = "1";

  const wrapper = document.createElement("div");
  wrapper.className = "custom-select";
  select.parentNode.insertBefore(wrapper, select);
  wrapper.appendChild(select); // hidden source of truth (CSS hides it)

  // The hidden native select is a labelable descendant of the surrounding
  // <label class="field">: a tap on any non-interactive content inside that
  // label (the caption text, an option row, the padding) would otherwise run
  // the label's activation behavior and forward the click to the select,
  // popping the OS-native picker on touch devices.  Canceling the click's
  // default action here suppresses exactly that forwarding; propagation is
  // untouched, so the button/option handlers below still run as before.
  const fieldLabel = select.closest("label");
  if (fieldLabel && !fieldLabel.dataset.csNoForward) {
    fieldLabel.dataset.csNoForward = "1";
    fieldLabel.addEventListener("click", (e) => e.preventDefault(), true);
  }

  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "custom-select-btn";
  btn.setAttribute("aria-haspopup", "listbox");
  btn.setAttribute("aria-expanded", "false");
  const label = document.createElement("span");
  label.className = "custom-select-label";
  const chev = document.createElement("span");
  chev.className = "custom-select-chevron";
  chev.setAttribute("aria-hidden", "true");
  chev.textContent = "▾";
  btn.appendChild(label);
  btn.appendChild(chev);

  const list = document.createElement("ul");
  list.className = "custom-select-list";
  list.setAttribute("role", "listbox");
  list.hidden = true;

  wrapper.appendChild(btn);
  wrapper.appendChild(list);

  function selectedOption() {
    return select.options[select.selectedIndex] || null;
  }

  function render() {
    const opts = [...select.options];
    list.innerHTML = "";
    for (const o of opts) {
      const li = document.createElement("li");
      li.className = "custom-select-option";
      li.setAttribute("role", "option");
      li.textContent = o.textContent;
      const selected = select.selectedIndex >= 0 && o === select.options[select.selectedIndex];
      li.setAttribute("aria-selected", String(selected));
      if (selected) li.classList.add("selected");
      li.addEventListener("click", () => {
        select.value = o.value;
        // Dispatch a real change event so existing listeners (localStorage
        // saves, etc.) fire exactly as they would for a native select.
        select.dispatchEvent(new Event("change", { bubbles: true }));
        render();
        closeWrapper(wrapper);
        btn.focus();
      });
      list.appendChild(li);
    }
    const sel = selectedOption();
    label.textContent = sel ? sel.textContent : "";
    btn.disabled = select.disabled;
    wrapper.classList.toggle("disabled", select.disabled);
  }

  btn.addEventListener("click", () => {
    if (select.disabled) return;
    const isOpen = wrapper.classList.contains("open");
    closeAllExcept(wrapper);
    if (isOpen) {
      closeWrapper(wrapper);
      return;
    }
    render();
    wrapper.classList.add("open");
    list.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    openWrappers.add(wrapper);
  });

  // Close on outside click / Escape (document-level, once per wrapper).
  document.addEventListener("click", (e) => {
    if (!wrapper.contains(e.target)) closeWrapper(wrapper);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && wrapper.classList.contains("open")) {
      closeWrapper(wrapper);
      btn.focus();
    }
  });

  // Re-render when the select's options change (i18n re-translation, LLM
  // model list fetch, language option copy) or when it is disabled/enabled.
  const observer = new MutationObserver(() => render());
  observer.observe(select, {
    childList: true, subtree: true, characterData: true,
    attributes: true, attributeFilter: ["disabled"],
  });

  // Re-render when the value is set programmatically (e.g. saved language).
  select.addEventListener("change", () => render());

  // Expose a manual refresh for callers that set .value without dispatching.
  wrapper._refresh = render;

  render();
}

export function refreshCustomSelect(select) {
  const wrapper = select && select.closest(".custom-select");
  if (wrapper && wrapper._refresh) wrapper._refresh();
}

// Replace a <select>'s options with the given entries ({value, text}),
// keeping the previous selection when it is still available (otherwise the
// first option becomes the default, as with a fresh native select).
export function fillSelect(select, entries) {
  const prev = select.value;
  select.innerHTML = "";
  for (const { value, text } of entries) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = text;
    select.appendChild(opt);
  }
  if (prev && [...select.options].some((o) => o.value === prev)) {
    select.value = prev;
  }
  refreshCustomSelect(select);
}

export function initCustomSelects(root = document) {
  for (const select of root.querySelectorAll("select")) initSelect(select);
}

initCustomSelects();
