"""LLM post-processing of the transcript (summarize / translate / custom
prompt) via a provider selected in the Advanced panel:

* ``custom``  - any local OpenAI-compatible server (e.g. LM Studio at
  127.0.0.1:1234); the historical default.
* ``gemini``  - Google Gemini (generativelanguage.googleapis.com).
* ``openai``  - OpenAI (api.openai.com).
* ``claude``  - Anthropic Claude (api.anthropic.com).

The app proxies the calls (see app.main's /api/llm/* routes) so the browser
never makes cross-origin requests to the LLM provider (no CORS concerns) and
the UI stays single-origin.  Each provider's request/response shape is
normalised here; the endpoints in app.main stay provider-agnostic.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Literal

from fastapi import HTTPException

#: LLM actions supported by the advanced panel.
LLMAction = Literal["summarize", "translate", "custom"]

#: LLM providers selectable in the advanced panel's provider dropdown.
#: "custom" = any local OpenAI-compatible server (the historical default).
LLMProvider = Literal["custom", "gemini", "openai", "claude"]

#: Valid provider ids, in dropdown order.
PROVIDERS: tuple[LLMProvider, ...] = ("custom", "gemini", "openai", "claude")

#: provider id -> the same id typed as its Literal (for type narrowing in
#: normalize_provider; a runtime membership test cannot narrow a Literal).
_PROVIDER_IDS: dict[str, LLMProvider] = {p: p for p in PROVIDERS}

#: Fixed API base URLs of the cloud providers.  The "custom" provider uses
#: the URL typed into the panel instead.
CLOUD_BASE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai": "https://api.openai.com/v1",
    "claude": "https://api.anthropic.com/v1",
}

#: Target-language names for the LLM prompts.  Mirrors the codes of the
#: UI language dropdowns; zh maps to Traditional Chinese to match the
#: app opencc output convention.
LLM_LANGUAGES = {
    "en": "English",
    "zh": "Traditional Chinese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "nl": "Dutch",
    "ru": "Russian",
    "uk": "Ukrainian",
    "ja": "Japanese",
    "ko": "Korean",
    "hi": "Hindi",
    "ar": "Arabic",
    "tr": "Turkish",
    "pl": "Polish",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "th": "Thai",
    "sv": "Swedish",
    "da": "Danish",
    "no": "Norwegian",
    "fi": "Finnish",
    "cs": "Czech",
    "el": "Greek",
    "he": "Hebrew",
    "ro": "Romanian",
    "hu": "Hungarian",
    "sk": "Slovak",
}


def llm_prompt(action: LLMAction, language: str, custom_prompt: str = "") -> str:
    """Build the system prompt for an LLM post-processing action.

    ``language`` is a UI language code or "auto": summarize writes in the
    chosen language (auto = the language of the transcription), translate
    targets the chosen language (auto = English, the historical default).
    ``custom`` uses the user's prompt verbatim (they fully control the
    instruction, including the language).

    Raises HTTPException(400) for an unknown language code (other than "auto").
    """
    if action == "custom":
        return custom_prompt
    if language == "auto":
        target = "the same language as the transcription"
        if action == "translate":
            target = "English"
    else:
        if language not in LLM_LANGUAGES:
            raise HTTPException(status_code=400, detail=f"Unknown language {language!r}.")
        target = LLM_LANGUAGES[language]
    if action == "summarize":
        return (
            "You are a helpful assistant. Write a concise summary of the "
            "transcription provided by the user, preserving the key facts "
            f"and decisions. Write the summary in {target}. "
            "Reply with the summary only - no preamble or commentary."
        )
    return (
        "You are a professional translator. Translate the transcription "
        f"provided by the user into {target}. Keep the original meaning, "
        "tone and punctuation as far as possible. Reply with the "
        "translation only - no preamble or commentary."
    )


def normalize_llm_base_url(url: str) -> str:
    """Validate/normalize the OpenAI-compatible API base URL (e.g. .../v1)."""
    base = (url or "").strip().rstrip("/")
    if not re.match(r"^https?://", base, re.IGNORECASE):
        raise HTTPException(status_code=400, detail="LLM URL must start with http:// or https://.")
    return base


def normalize_provider(provider: str) -> LLMProvider:
    """Validate a provider id from the UI against the known set."""
    key = (provider or "custom").strip().lower()
    if key not in _PROVIDER_IDS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown LLM provider {provider!r}; use one of: {', '.join(PROVIDERS)}.",
        )
    return _PROVIDER_IDS[key]


def require_api_key(provider: LLMProvider, api_key: str) -> None:
    """The three cloud providers require an API token; the custom (local)
    provider may run without one (e.g. LM Studio needs none)."""
    if provider != "custom" and not api_key:
        raise HTTPException(
            status_code=400,
            detail="An API key is required for the selected provider.",
        )


def build_models_request(
    provider: LLMProvider, base_url: str, api_key: str
) -> tuple[str, dict[str, str]]:
    """(url, headers) for the provider's model-list endpoint."""
    if provider == "custom":
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return f"{normalize_llm_base_url(base_url)}/models", headers
    if provider == "openai":
        return (
            f"{CLOUD_BASE_URLS['openai']}/models",
            {"Accept": "application/json", "Authorization": f"Bearer {api_key}"},
        )
    if provider == "gemini":
        # Header auth keeps the key out of the URL (and out of any logs).
        return (
            f"{CLOUD_BASE_URLS['gemini']}/models",
            {"Accept": "application/json", "x-goog-api-key": api_key},
        )
    # claude
    return (
        f"{CLOUD_BASE_URLS['claude']}/models",
        {
            "Accept": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
    )


def build_chat_request(
    provider: LLMProvider,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_text: str,
    temperature: float = 0.3,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """(url, headers, body) for the provider's completion endpoint — each
    provider's native request shape, normalised from one set of inputs."""
    if provider in ("custom", "openai"):
        base = (
            normalize_llm_base_url(base_url) if provider == "custom" else CLOUD_BASE_URLS["openai"]
        )
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "temperature": temperature,
            "stream": False,
        }
        return f"{base}/chat/completions", headers, body
    if provider == "gemini":
        # Model ids may arrive with or without the "models/" prefix.
        model_id = model.removeprefix("models/")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-goog-api-key": api_key,
        }
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": {"temperature": temperature},
        }
        return (
            f"{CLOUD_BASE_URLS['gemini']}/models/{model_id}:generateContent",
            headers,
            body,
        )
    # claude
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }
    body = {
        "model": model,
        "max_tokens": 8192,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_text}],
        "temperature": temperature,
    }
    return f"{CLOUD_BASE_URLS['claude']}/messages", headers, body


def extract_models(provider: LLMProvider, data: dict[str, Any]) -> list[str]:
    """Model ids from a provider's model-list response, sorted."""
    models: list[str] = []
    if provider == "gemini":
        # {"models": [{"name": "models/gemini-...",
        #              "supportedGenerationMethods": [...]}]}
        for item in data.get("models") or []:
            name = str(item.get("name") or "")
            methods = item.get("supportedGenerationMethods")
            # Only text-generation models are relevant here, and the generate
            # URL wants the bare id (the list response prefixes "models/").
            if name.startswith("models/") and (methods is None or "generateContent" in methods):
                models.append(name.removeprefix("models/"))
    else:
        # OpenAI-compatible {"data": [{"id": ...}]} — used by custom,
        # openai and claude alike.
        models = [str(item.get("id")) for item in data.get("data") or [] if item.get("id")]
    return sorted(set(models))


def extract_reply_text(provider: LLMProvider, data: dict[str, Any]) -> str:
    """The completion text from a provider's response, or "" when absent."""
    try:
        if provider == "gemini":
            return str(data["candidates"][0]["content"]["parts"][0]["text"])
        if provider == "claude":
            for block in data["content"]:
                if block.get("type") == "text":
                    return str(block.get("text") or "")
            # No text block: same malformed-response handling as the others.
            raise IndexError("no text block in Claude response")
        # custom + openai: OpenAI chat-completions shape.
        return str(data["choices"][0]["message"]["content"] or "")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise HTTPException(
            status_code=502, detail=f"Unexpected LLM response: {str(data)[:200]}"
        ) from None


def llm_error_message(exc: Exception) -> str:
    """Human-readable message for a failed provider call; surfaces the
    provider's own error body (e.g. a 401 invalid-key response) when the
    failure was an HTTP error."""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read().decode("utf-8", "replace").strip()[:300]
        except Exception:  # noqa: BLE001 — best-effort body read
            body = ""
        return f"HTTP {exc.code} from the LLM provider: {body or exc.reason}"
    return str(exc)


def http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Blocking JSON request (always run via asyncio.to_thread).  Stdlib
    urllib only - no extra dependency for talking to an LLM provider."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    if data is not None:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))
