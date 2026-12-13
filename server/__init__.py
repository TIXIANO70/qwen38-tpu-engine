"""HTTP API server and parsers for qwen38-tpu-engine."""

from server.api import Qwen38HTTPServer, Qwen38RequestHandler, ServerContext, create_server
from server.parsers import (
    ChatTemplateRenderer,
    StopFilter,
    TokenizerAdapter,
    TokenStream,
    anthropic_to_messages,
    build_forced_tool_suffix,
    detect_initial_mode,
    encode_prompt_with_suffix,
    load_chat_template_source,
    openai_to_messages,
    parse_qwen3_coder_tool_calls,
    parse_tool_call_body,
    resolve_thinking_controls,
    stops_of,
    tool_choice_of,
)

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
    "tool_choice_of",
]
