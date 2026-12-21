"""Tests for /v1/chat/generation route validation and engine routing."""

import json
from unittest import mock

import pytest

from api.routes.chat_generation import _generate_manim_preview


class TestGenerateManimPreview:
    def test_rejects_class_name_with_shell_metacharacters(self):
        result = json.loads(_generate_manim_preview("class GenScene(Scene): pass", "Foo; rm -rf /"))
        assert "error" in result
        assert result["images"] == []

    def test_rejects_class_name_with_path_traversal(self):
        result = json.loads(_generate_manim_preview("class GenScene(Scene): pass", "../../etc/passwd"))
        assert "error" in result

    def test_invalid_class_name_never_reaches_subprocess(self):
        with mock.patch("api.routes.chat_generation.subprocess.run") as mock_run:
            _generate_manim_preview("class GenScene(Scene): pass", "$(whoami)")
        mock_run.assert_not_called()

    def test_valid_class_name_runs_subprocess_without_shell(self):
        subprocess_result = mock.MagicMock()
        subprocess_result.returncode = 0

        with mock.patch("api.routes.chat_generation.subprocess.run", return_value=subprocess_result) as mock_run:
            with mock.patch("os.listdir", return_value=[]):
                with mock.patch("builtins.open", mock.mock_open()):
                    _generate_manim_preview("class GenScene(Scene): pass", "GenScene")

        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        assert isinstance(args[0], list)
        assert "GenScene" in args[0]
        assert kwargs.get("shell") is not True


class TestChatGenerationEngineValidation:
    def test_invalid_engine_returns_400(self, client):
        resp = client.post("/v1/chat/generation", json={
            "prompt": "draw a circle",
            "engine": "unknown_engine",
        })
        assert resp.status_code == 400
        data = resp.get_json()
        assert "error" in data
        assert "engine" in data["error"].lower()

    def test_invalid_model_for_openai_returns_400(self, client):
        resp = client.post("/v1/chat/generation", json={
            "prompt": "draw a circle",
            "engine": "openai",
            "model": "gpt-99-turbo",
        })
        assert resp.status_code == 400
        data = resp.get_json()
        assert "gpt-99-turbo" in data["error"]

    def test_invalid_model_for_anthropic_returns_400(self, client):
        resp = client.post("/v1/chat/generation", json={
            "prompt": "draw a circle",
            "engine": "anthropic",
            "model": "claude-fake-9",
        })
        assert resp.status_code == 400

    def test_invalid_model_for_deepseek_returns_400(self, client):
        resp = client.post("/v1/chat/generation", json={
            "prompt": "draw a circle",
            "engine": "deepseek",
            "model": "r2",
        })
        assert resp.status_code == 400

    def test_valid_openai_model_passes_validation(self, client, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        with mock.patch("openai.OpenAI") as mock_openai:
            mock_stream = mock.MagicMock()
            mock_stream.__iter__ = mock.Mock(return_value=iter([]))
            mock_openai.return_value.responses.create.return_value = mock_stream
            resp = client.post("/v1/chat/generation", json={
                "prompt": "draw a circle",
                "engine": "openai",
                "model": "gpt-6.1-terra",
            })
        assert resp.status_code == 200

    def test_valid_anthropic_model_passes_validation(self, client, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        with mock.patch("anthropic.Anthropic") as mock_anthropic:
            mock_stream = mock.MagicMock()
            mock_stream.__iter__ = mock.Mock(return_value=iter([]))
            mock_anthropic.return_value.messages.create.return_value = mock_stream
            resp = client.post("/v1/chat/generation", json={
                "prompt": "draw a circle",
                "engine": "anthropic",
                "model": "claude-sonnet-4-6",
            })
        assert resp.status_code == 200

    def test_featherless_accepts_any_model(self, client, monkeypatch):
        monkeypatch.setenv("FEATHERLESS_API_KEY", "test-key")
        with mock.patch("openai.OpenAI") as mock_openai:
            mock_stream = mock.MagicMock()
            mock_stream.__iter__ = mock.Mock(return_value=iter([]))
            mock_openai.return_value.chat.completions.create.return_value = mock_stream
            resp = client.post("/v1/chat/generation", json={
                "prompt": "draw a circle",
                "engine": "featherless",
                "model": "any-open-weight-model",
            })
        assert resp.status_code == 200

    def test_invalid_model_for_moonshot_returns_400(self, client):
        resp = client.post("/v1/chat/generation", json={
            "prompt": "draw a circle",
            "engine": "moonshot",
            "model": "kimi-fake-1",
        })
        assert resp.status_code == 400

    def test_valid_moonshot_model_passes_validation(self, client, monkeypatch):
        monkeypatch.setenv("MOONSHOT_API_KEY", "test-key")
        with mock.patch("openai.OpenAI") as mock_openai:
            mock_stream = mock.MagicMock()
            mock_stream.__iter__ = mock.Mock(return_value=iter([]))
            mock_openai.return_value.chat.completions.create.return_value = mock_stream
            resp = client.post("/v1/chat/generation", json={
                "prompt": "draw a circle",
                "engine": "moonshot",
                "model": "kimi-k2.7-code",
            })
        assert resp.status_code == 200

    def test_litellm_accepts_any_model(self, client):
        import sys
        litellm_stub = sys.modules["litellm"]
        litellm_stub.completion.return_value = iter([])
        resp = client.post("/v1/chat/generation", json={
            "prompt": "draw a circle",
            "engine": "litellm",
            "model": "groq/llama-3.3-70b",
        })
        assert resp.status_code == 200


class TestChatGenerationModelDefaults:
    def test_gpt_6_astra_passes_validation(self, client, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        with mock.patch("openai.OpenAI") as mock_openai:
            mock_openai.return_value.responses.create.return_value = iter([])
            resp = client.post("/v1/chat/generation", json={
                "prompt": "draw a circle",
                "engine": "openai",
                "model": "gpt-6-astra",
            })
        assert resp.status_code == 200

    def test_openai_default_model_is_gpt_6_1_terra(self, client, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        captured = {}
        with mock.patch("openai.OpenAI") as mock_openai:
            def capture(**kwargs):
                captured.update(kwargs)
                return iter([])
            mock_openai.return_value.responses.create.side_effect = capture
            client.post("/v1/chat/generation", json={"prompt": "test", "engine": "openai"})
        assert captured.get("model") == "gpt-6.1-terra"

    def test_anthropic_default_model_is_claude_sonnet_5_5(self, client, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        captured = {}
        with mock.patch("anthropic.Anthropic") as mock_anthropic:
            def capture(**kwargs):
                captured.update(kwargs)
                return iter([])
            mock_anthropic.return_value.messages.create.side_effect = capture
            client.post("/v1/chat/generation", json={"prompt": "test", "engine": "anthropic"})
        assert captured.get("model") == "claude-sonnet-5-5"

    def test_moonshot_default_model_is_kimi_k3(self, client, monkeypatch):
        monkeypatch.setenv("MOONSHOT_API_KEY", "test-key")
        captured = {}
        with mock.patch("openai.OpenAI") as mock_openai:
            def capture(**kwargs):
                captured.update(kwargs)
                return iter([])
            mock_openai.return_value.chat.completions.create.side_effect = capture
            client.post("/v1/chat/generation", json={"prompt": "test", "engine": "moonshot"})
        assert captured.get("model") == "kimi-k3"


class TestChatGenerationPromptMessages:
    def test_prompt_converted_to_messages(self, client, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        captured = {}
        with mock.patch("openai.OpenAI") as mock_openai:
            def capture(**kwargs):
                captured.update(kwargs)
                return iter([])
            mock_openai.return_value.responses.create.side_effect = capture
            client.post("/v1/chat/generation", json={
                "prompt": "draw a blue circle",
                "engine": "openai",
            })
        messages = captured.get("input", [])
        user_messages = [m for m in messages if m.get("role") == "user"]
        assert any("blue circle" in str(m.get("content", "")) for m in user_messages)

    def test_empty_body_returns_400(self, client):
        resp = client.post("/v1/chat/generation",
                           content_type="application/json", data="")
        assert resp.status_code == 400


class TestOpenAIPreviewLoop:
    def test_preview_result_is_sent_back(self, client, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        call = mock.MagicMock()
        call.type = "function_call"
        call.name = "get_preview"
        call.call_id = "call_1"
        call.arguments = '{"code": "x", "class_name": "GenScene"}'
        call.model_dump.return_value = {"type": "function_call", "call_id": "call_1"}
        first = mock.MagicMock(type="response.completed")
        first.response.output = [call]
        second = mock.MagicMock(type="response.output_text.delta", delta="done")
        requests = []
        streams = iter([[first], [second]])

        def capture(**kwargs):
            requests.append(kwargs)
            return iter(next(streams))

        preview = '{"message": "ok", "images": [{"base64": "aGk="}]}'
        with mock.patch("openai.OpenAI") as mock_openai, mock.patch(
            "api.routes.chat_generation._generate_manim_preview", return_value=preview
        ):
            mock_openai.return_value.responses.create.side_effect = capture
            resp = client.post("/v1/chat/generation", json={"prompt": "draw", "engine": "openai"})
            body = resp.get_data(as_text=True)

        assert "done" in body
        assert requests[0]["store"] is False
        items = requests[1]["input"]
        assert {"type": "function_call_output", "call_id": "call_1", "output": "ok"} in items
        assert items[-1]["content"][-1]["type"] == "input_image"


class TestAnthropicPreviewLoop:
    def test_thinking_and_tool_input_are_sent_back(self, client, monkeypatch):
        from types import SimpleNamespace as NS

        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

        def start(**block):
            return NS(type="content_block_start", content_block=NS(**block))

        def delta(**fields):
            return NS(type="content_block_delta", delta=NS(**fields))

        first = [
            start(type="thinking"),
            delta(type="thinking_delta", thinking="hmm"),
            delta(type="signature_delta", signature="sig"),
            NS(type="content_block_stop"),
            start(type="tool_use", id="tool_1"),
            delta(type="input_json_delta", partial_json='{"code": "x", "class_name": "GenScene"}'),
            NS(type="content_block_stop"),
            NS(type="message_stop"),
        ]
        requests = []
        streams = iter([first, [NS(type="message_stop")]])

        def capture(**kwargs):
            requests.append(kwargs)
            return iter(next(streams))

        preview = '{"images": [{"base64": "aGk="}]}'
        with mock.patch("anthropic.Anthropic") as mock_anthropic, mock.patch(
            "api.routes.chat_generation._generate_manim_preview", return_value=preview
        ):
            mock_anthropic.return_value.messages.create.side_effect = capture
            client.post("/v1/chat/generation", json={"prompt": "draw", "engine": "anthropic"}).get_data()

        blocks = requests[1]["messages"][1]["content"]
        assert blocks[0] == {"type": "thinking", "thinking": "hmm", "signature": "sig"}
        assert blocks[1]["input"] == {"code": "x", "class_name": "GenScene"}
