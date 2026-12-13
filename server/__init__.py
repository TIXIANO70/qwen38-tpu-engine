"""HTTP API server and parsers for qwen38-tpu-engine."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Qwen38HTTPServer": ("server.api", "Qwen38HTTPServer"),
    "Qwen38RequestHandler": ("server.api", "Qwen38RequestHandler"),
    "ServerContext": ("server.api", "ServerContext"),
    "create_server": ("server.api", "create_server"),
    "ChatTemplateRenderer": ("server.parsers", "ChatTemplateRenderer"),
    "StopFilter": ("server.parsers", "StopFilter"),
    "TokenStream": ("server.parsers", "TokenStream"),
    "TokenizerAdapter": ("server.parsers", "TokenizerAdapter"),
    "anthropic_to_messages": ("server.parsers", "anthropic_to_messages"),
    "build_forced_tool_suffix": ("server.parsers", "build_forced_tool_suffix"),
    "detect_initial_mode": ("server.parsers", "detect_initial_mode"),
    "encode_prompt_with_suffix": ("server.parsers", "encode_prompt_with_suffix"),
    "load_chat_template_source": ("server.parsers", "load_chat_template_source"),
    "openai_to_messages": ("server.parsers", "openai_to_messages"),
    "parse_qwen3_coder_tool_calls": ("server.parsers", "parse_qwen3_coder_tool_calls"),
    "parse_tool_call_body": ("server.parsers", "parse_tool_call_body"),
    "resolve_thinking_controls": ("server.parsers", "resolve_thinking_controls"),
    "stops_of": ("server.parsers", "stops_of"),
    "strict_json_loads": ("server.parsers", "strict_json_loads"),
    "tool_choice_of": ("server.parsers", "tool_choice_of"),
}

__all__ = [
    "ChatTemplateRenderer",
    "Qwen38HTTPServer",
    "Qwen38RequestHandler",
    "ServerContext",
    "StopFilter",
    "TokenStream",
    "TokenizerAdapter",
    "anthropic_to_messages",
    "build_forced_tool_suffix",
    "create_server",
    "detect_initial_mode",
    "encode_prompt_with_suffix",
    "load_chat_template_source",
    "openai_to_messages",
    "parse_qwen3_coder_tool_calls",
    "parse_tool_call_body",
    "resolve_thinking_controls",
    "stops_of",
    "strict_json_loads",
    "tool_choice_of",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
