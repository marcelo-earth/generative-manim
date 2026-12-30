"""Tests for the /v1/models endpoint."""

import pytest


class TestModelsEndpoint:
    def test_returns_200(self, client):
        resp = client.get("/v1/models")
        assert resp.status_code == 200

    def test_response_has_engines_key(self, client):
        data = client.get("/v1/models").get_json()
        assert "engines" in data
        assert isinstance(data["engines"], list)

    def test_all_six_engines_present(self, client):
        data = client.get("/v1/models").get_json()
        engine_names = {e["engine"] for e in data["engines"]}
        assert engine_names == {"openai", "anthropic", "gemini", "featherless", "litellm", "moonshot"}

    def test_engine_shape(self, client):
        data = client.get("/v1/models").get_json()
        for entry in data["engines"]:
            assert "engine" in entry
            assert "configured" in entry
            assert "default" in entry
            assert "models" in entry
            assert isinstance(entry["configured"], bool)
            assert isinstance(entry["models"], list)

    def test_configured_false_when_no_key(self, client, monkeypatch):
        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY",
                    "FEATHERLESS_API_KEY", "LITELLM_API_KEY", "MOONSHOT_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        data = client.get("/v1/models").get_json()
        for entry in data["engines"]:
            assert entry["configured"] is False, f"{entry['engine']} should not be configured"

    def test_configured_true_when_key_set(self, client, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        data = client.get("/v1/models").get_json()
        openai_entry = next(e for e in data["engines"] if e["engine"] == "openai")
        assert openai_entry["configured"] is True

    def test_openai_models_include_the_current_tiered_catalog(self, client):
        data = client.get("/v1/models").get_json()
        openai = next(e for e in data["engines"] if e["engine"] == "openai")
        model_ids = [model["id"] for model in openai["models"]]
        assert {"gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"} <= set(model_ids)

    def test_anthropic_default_is_claude_sonnet_5_5(self, client):
        data = client.get("/v1/models").get_json()
        anthropic = next(e for e in data["engines"] if e["engine"] == "anthropic")
        assert anthropic["default"] == "claude-sonnet-5-5"

    def test_anthropic_models_include_claude_5_and_4(self, client):
        data = client.get("/v1/models").get_json()
        anthropic = next(e for e in data["engines"] if e["engine"] == "anthropic")
        model_ids = [m["id"] for m in anthropic["models"]]
        assert "claude-sonnet-5" in model_ids
        assert "claude-opus-4-8" in model_ids
        assert "claude-fable-5" in model_ids
        assert "claude-sonnet-4-6" in model_ids
        assert "claude-opus-4-7" in model_ids

    def test_litellm_has_note(self, client):
        data = client.get("/v1/models").get_json()
        litellm = next(e for e in data["engines"] if e["engine"] == "litellm")
        assert "note" in litellm

    def test_moonshot_default_is_kimi_k3(self, client):
        data = client.get("/v1/models").get_json()
        moonshot = next(e for e in data["engines"] if e["engine"] == "moonshot")
        assert moonshot["default"] == "kimi-k3"

    def test_moonshot_models_include_kimi_k3_and_code(self, client):
        data = client.get("/v1/models").get_json()
        moonshot = next(e for e in data["engines"] if e["engine"] == "moonshot")
        model_ids = [m["id"] for m in moonshot["models"]]
        assert "kimi-k3" in model_ids
        assert "kimi-k2.7-code" in model_ids
