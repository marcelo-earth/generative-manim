"""List available models grouped by engine."""

import os

from flask import Blueprint, jsonify

models_bp = Blueprint("models", __name__)

_ENGINES = {
    "openai": {
        "env_var": "OPENAI_API_KEY",
        "default": "gpt-6.1-terra",
        "models": [
            {"id": "gpt-6.3-astra", "description": "GPT-6.3 Astra: flagship model for the hardest projects"},
            {"id": "gpt-6.2-sol", "description": "GPT-6.2 Sol: everyday work, from coding to agents"},
            {"id": "gpt-6.1-terra", "description": "GPT-6.1 Terra: fast, efficient model with clear writing"},
            {"id": "gpt-6-luna", "description": "GPT-6 Luna: most efficient, for focused high-volume tasks"},
            {"id": "gpt-6-astra", "description": "GPT-6 Astra: previous-generation Astra"},
            {"id": "gpt-5.6-sol", "description": "GPT-5.6 Sol: frontier model for complex professional work"},
            {"id": "gpt-5.6-terra", "description": "GPT-5.6 Terra: balances intelligence and cost"},
            {"id": "gpt-5.6-luna", "description": "GPT-5.6 Luna: fastest, most cost-efficient tier"},
            {"id": "gpt-4o", "description": "GPT-4o: OpenAI's multimodal model"},
            {"id": "o1-mini", "description": "o1-mini: compact reasoning model"},
        ],
    },
    "anthropic": {
        "env_var": "ANTHROPIC_API_KEY",
        "default": "claude-sonnet-5-5",
        "models": [
            {"id": "claude-fable-5-2", "description": "Claude Fable 5.2: most capable model, for demanding reasoning and long-horizon agentic work"},
            {"id": "claude-opus-5-5", "description": "Claude Opus 5.5: long-running agentic coding and knowledge work"},
            {"id": "claude-sonnet-5-5", "description": "Claude Sonnet 5.5: best combination of speed and intelligence"},
            {"id": "claude-haiku-5-5", "description": "Claude Haiku 5.5: fastest, for high-volume tasks"},
            {"id": "claude-fable-5", "description": "Claude Fable 5: previous-generation Fable"},
            {"id": "claude-opus-4-8", "description": "Claude Opus 4.8: previous-generation Opus"},
            {"id": "claude-sonnet-5", "description": "Claude Sonnet 5: previous-generation Sonnet"},
            {"id": "claude-sonnet-4-6", "description": "Claude Sonnet 4.6: previous-generation balanced model"},
            {"id": "claude-opus-4-7", "description": "Claude Opus 4.7: previous-generation Opus"},
            {"id": "claude-haiku-4-5-20251001", "description": "Claude Haiku 4.5: previous-generation Haiku"},
            {"id": "claude-3-5-sonnet-20241022", "description": "Claude 3.5 Sonnet (legacy)"},
        ],
    },
    "gemini": {
        "env_var": "GEMINI_API_KEY",
        "default": "gemini-2.5-flash",
        "models": [
            {"id": "gemini-2.5-flash", "description": "Gemini 2.5 Flash: fast and efficient"},
            {"id": "gemini-2.5-pro", "description": "Gemini 2.5 Pro: highest capability"},
        ],
    },
    "featherless": {
        "env_var": "FEATHERLESS_API_KEY",
        "default": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "models": [
            {"id": "Qwen/Qwen2.5-Coder-7B-Instruct", "description": "Qwen 2.5 Coder 7B"},
            {"id": "Qwen/Qwen2.5-Coder-32B-Instruct", "description": "Qwen 2.5 Coder 32B"},
            {"id": "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct", "description": "DeepSeek Coder V2 Lite"},
            {"id": "meta-llama/CodeLlama-7b-Instruct-hf", "description": "CodeLlama 7B"},
        ],
    },
    "litellm": {
        "env_var": "LITELLM_API_KEY",
        "default": "openai/gpt-6.1-terra",
        "models": [],
        "note": "Accepts any model string supported by LiteLLM (e.g. openai/gpt-6.1-terra, anthropic/claude-sonnet-5-5).",
    },
    "moonshot": {
        "env_var": "MOONSHOT_API_KEY",
        "default": "kimi-k3",
        "models": [
            {"id": "kimi-k3", "description": "Kimi K3: Moonshot AI's flagship model, 1M-token context with always-on thinking mode"},
            {"id": "kimi-k2.7-code", "description": "Kimi K2.7 Code: Moonshot AI's coding-specialized agentic model"},
        ],
    },
}


@models_bp.route("/v1/models", methods=["GET"])
def list_models():
    result = []
    for engine, info in _ENGINES.items():
        configured = bool(os.getenv(info["env_var"]))
        entry = {
            "engine": engine,
            "configured": configured,
            "default": info["default"],
            "models": info["models"],
        }
        if "note" in info:
            entry["note"] = info["note"]
        result.append(entry)

    return jsonify({"engines": result}), 200
