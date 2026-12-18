"""Unit tests for the LLM provider abstraction in app.llm.

These cover the pure helpers (provider validation, request building,
response parsing) without any network access: the provider-specific
request shapes (custom/OpenAI chat-completions, Gemini generateContent,
Claude messages) and the model-list parsing for each shape.
"""

import io
import urllib.error

import pytest
from fastapi import HTTPException

from app import llm


class TestNormalizeProvider:
    def test_known_providers_pass_through(self):
        for name in ("custom", "gemini", "openai", "claude"):
            assert llm.normalize_provider(name) == name

    def test_case_and_whitespace_tolerated(self):
        assert llm.normalize_provider("  GEMINI ") == "gemini"

    def test_empty_defaults_to_custom(self):
        assert llm.normalize_provider("") == "custom"

    def test_unknown_provider_raises_400(self):
        with pytest.raises(HTTPException) as excinfo:
            llm.normalize_provider("mistral")
        assert excinfo.value.status_code == 400
        assert "mistral" in str(excinfo.value.detail)


class TestRequireApiKey:
    def test_custom_provider_may_have_no_key(self):
        llm.require_api_key("custom", "")  # must not raise

    @pytest.mark.parametrize("provider", ["gemini", "openai", "claude"])
    def test_cloud_providers_require_a_key(self, provider):
        with pytest.raises(HTTPException) as excinfo:
            llm.require_api_key(provider, "")
        assert excinfo.value.status_code == 400

    def test_cloud_provider_with_key_passes(self):
        llm.require_api_key("openai", "sk-test")  # must not raise


class TestBuildModelsRequest:
    def test_custom_uses_typed_base_url(self):
        url, headers = llm.build_models_request("custom", "http://127.0.0.1:1234/v1", "")
        assert url == "http://127.0.0.1:1234/v1/models"
        assert "Authorization" not in headers

    def test_custom_sends_bearer_when_key_given(self):
        _url, headers = llm.build_models_request("custom", "http://x/v1", "tok")
        assert headers["Authorization"] == "Bearer tok"

    @pytest.mark.parametrize(
        "provider,expected_url,expected_key",
        [
            ("openai", "https://api.openai.com/v1/models", "Bearer sk-test"),
            ("gemini", "https://generativelanguage.googleapis.com/v1beta/models", "sk-test"),
            ("claude", "https://api.anthropic.com/v1/models", "sk-test"),
        ],
    )
    def test_cloud_provider_urls(self, provider, expected_url, expected_key):
        url, headers = llm.build_models_request(provider, "ignored", "sk-test")
        assert url == expected_url
        auth_values = [v for k, v in headers.items() if "key" in k.lower() or k == "Authorization"]
        assert expected_key in auth_values

    def test_claude_models_request_has_version_header(self):
        _url, headers = llm.build_models_request("claude", "", "k")
        assert headers["anthropic-version"] == "2023-06-01"


class TestBuildChatRequest:
    def test_custom_and_openai_share_chat_completions_shape(self):
        for provider in ("custom", "openai"):
            url, _headers, body = llm.build_chat_request(
                provider, "http://127.0.0.1:1234/v1", "", "m1", "sys", "usr", 0.3
            )
            assert url.endswith("/chat/completions")
            assert body["model"] == "m1"
            assert body["stream"] is False
            roles = [m["role"] for m in body["messages"]]
            assert roles == ["system", "user"]
            assert body["messages"][0]["content"] == "sys"
            assert body["messages"][1]["content"] == "usr"

    def test_custom_url_is_normalised(self):
        # normalize_llm_base_url validates the scheme and strips trailing
        # slashes but does not append /v1 — the URL is used as typed.
        url, _headers, _body = llm.build_chat_request(
            "custom", "http://127.0.0.1:1234", "", "m", "s", "u"
        )
        assert url == "http://127.0.0.1:1234/chat/completions"

    def test_gemini_uses_generate_content_with_system_instruction(self):
        url, headers, body = llm.build_chat_request(
            "gemini", "", "k", "gemini-2.5-flash", "sys", "usr", 0.3
        )
        assert url == (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-2.5-flash:generateContent"
        )
        assert headers["x-goog-api-key"] == "k"
        assert body["system_instruction"]["parts"][0]["text"] == "sys"
        assert body["contents"][0]["parts"][0]["text"] == "usr"

    def test_gemini_strips_models_prefix_from_model_id(self):
        url, _headers, _body = llm.build_chat_request(
            "gemini", "", "k", "models/gemini-2.5-pro", "s", "u"
        )
        assert url.endswith("/gemini-2.5-pro:generateContent")

    def test_claude_uses_messages_endpoint(self):
        url, headers, body = llm.build_chat_request(
            "claude", "", "k", "claude-x", "sys", "usr", 0.3
        )
        assert url == "https://api.anthropic.com/v1/messages"
        assert headers["x-api-key"] == "k"
        assert headers["anthropic-version"] == "2023-06-01"
        assert body["system"] == "sys"
        assert body["messages"] == [{"role": "user", "content": "usr"}]
        assert body["max_tokens"] == 8192


class TestExtractModels:
    def test_openai_style_data_list(self):
        for provider in ("custom", "openai", "claude"):
            data = {"data": [{"id": "b-model"}, {"id": "a-model"}, {"id": None}]}
            assert llm.extract_models(provider, data) == ["a-model", "b-model"]

    def test_gemini_strips_models_prefix_and_filters_by_method(self):
        data = {
            "models": [
                {
                    "name": "models/gemini-2.5-pro",
                    "supportedGenerationMethods": ["generateContent", "countTokens"],
                },
                {
                    "name": "models/embedding-001",
                    "supportedGenerationMethods": ["embedContent"],
                },
                {
                    "name": "models/gemini-2.5-flash",
                    "supportedGenerationMethods": [],
                },
            ]
        }
        # gemini-2.5-flash has an empty methods list (generateContent not
        # supported) and is filtered out; embedding-001 lacks the method too.
        assert llm.extract_models("gemini", data) == ["gemini-2.5-pro"]

    def test_gemini_accepts_missing_methods_field(self):
        assert llm.extract_models("gemini", {"models": [{"name": "models/x"}]}) == ["x"]

    def test_empty_responses(self):
        assert llm.extract_models("gemini", {}) == []
        assert llm.extract_models("openai", {}) == []


class TestExtractReplyText:
    def test_openai_style_choices(self):
        for provider in ("custom", "openai"):
            data = {"choices": [{"message": {"content": "hello"}}]}
            assert llm.extract_reply_text(provider, data) == "hello"

    def test_gemini_candidates(self):
        data = {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}
        assert llm.extract_reply_text("gemini", data) == "hi"

    def test_claude_content_blocks(self):
        data = {
            "content": [
                {"type": "thinking", "thinking": "..."},
                {"type": "text", "text": "hello"},
            ]
        }
        assert llm.extract_reply_text("claude", data) == "hello"

    @pytest.mark.parametrize(
        "provider,data",
        [
            ("gemini", {"candidates": []}),
            ("claude", {"content": []}),
            ("openai", {"choices": []}),
            ("custom", {}),
        ],
    )
    def test_malformed_response_raises_502(self, provider, data):
        with pytest.raises(HTTPException) as excinfo:
            llm.extract_reply_text(provider, data)
        assert excinfo.value.status_code == 502


class TestLlmErrorMessage:
    def test_http_error_includes_status_and_body(self):
        exc = urllib.error.HTTPError(
            "https://api.example/v1/models",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"error": "invalid key"}'),
        )
        msg = llm.llm_error_message(exc)
        assert "401" in msg
        assert "invalid key" in msg

    def test_plain_exception_stringified(self):
        assert llm.llm_error_message(ValueError("boom")) == "boom"


class TestNormalizeLlmBaseUrl:
    @pytest.mark.parametrize(
        "given,expected",
        [
            ("http://127.0.0.1:1234/v1", "http://127.0.0.1:1234/v1"),
            ("http://127.0.0.1:1234", "http://127.0.0.1:1234"),
            ("http://127.0.0.1:1234/", "http://127.0.0.1:1234"),
            ("https://example.com/v1/", "https://example.com/v1"),
        ],
    )
    def test_normalisation(self, given, expected):
        assert llm.normalize_llm_base_url(given) == expected

    @pytest.mark.parametrize("given", ["", "localhost:1234/v1", "ftp://x/v1"])
    def test_missing_scheme_raises_400(self, given):
        with pytest.raises(HTTPException) as excinfo:
            llm.normalize_llm_base_url(given)
        assert excinfo.value.status_code == 400
