"""Phase 5 tests: Qwen3.8 sandboxed Jinja template (+ transformers parity), UTF-8/CJK TokenStream,
StopFilter, O(N) qwen3_coder XML parser, and hardened OpenAI/Anthropic HTTP/SSE server.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import jinja2.exceptions
import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

from engine.scheduler import QueueFullError, QueueTimeoutError, Request
from server.api import ServerContext, create_server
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
    resolve_thinking_controls,
    stops_of,
    strict_json_loads,
    tool_choice_of,
)

# Faithful Qwen3.8-style template exercising {%- generation %}, tojson(indent=2), |items,
# reasoning_effort domain (xhigh/medium/low), enable_thinking, strftime_now, and raise_exception.
QWEN38_LIKE_TEMPLATE = r"""{%- set effort = reasoning_effort|default('xhigh') -%}
{%- if effort not in ['xhigh', 'medium', 'low'] -%}
{{- raise_exception('Unexpected reasoning effort: ' ~ effort) -}}
{%- endif -%}
{%- if tools -%}
{{- '<|im_start|>system\n' -}}
{%- if messages[0].role == 'system' -%}
{{- messages[0].content + '\n\n' -}}
{%- endif -%}
{{- '# Tools\n' -}}
{%- for tool in tools -%}
{{- tool | tojson(indent=2) + '\n' -}}
{%- endfor -%}
{{- '<|im_end|>\n' -}}
{%- elif messages[0].role == 'system' -%}
{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' -}}
{%- endif -%}
{%- for message in messages -%}
{%- if message.role == 'system' and loop.first -%}{%- continue -%}{%- endif -%}
{%- if message.role == 'system' -%}
{{- raise_exception('System message must be at the beginning.') -}}
{%- endif -%}
{%- if message.role == 'user' -%}
{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' -}}
{%- elif message.role == 'tool' -%}
{{- '<|im_start|>user\n<tool_response>\n' + message.content + '\n</tool_response><|im_end|>\n' -}}
{%- elif message.role == 'assistant' -%}
{{- '<|im_start|>assistant\n' -}}
{%- generation -%}
{%- if message.reasoning_content is defined and message.reasoning_content -%}
{{- '<think>\n' + message.reasoning_content + '\n</think>\n\n' -}}
{%- endif -%}
{%- if message.content -%}
{{- message.content -}}
{%- endif -%}
{%- if message.tool_calls is defined and message.tool_calls -%}
{%- for tc in message.tool_calls -%}
{{- '<tool_call>\n<function=' + tc.function.name + '>\n' -}}
{%- for k, v in tc.function.arguments | items -%}
{{- '<parameter=' + k + '>\n' -}}
{{- (v if v is string else (v | tojson)) + '\n</parameter>\n' -}}
{%- endfor -%}
{{- '</function>\n</tool_call>\n' -}}
{%- endfor -%}
{%- endif -%}
{%- endgeneration -%}
{{- '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}
{{- '<think>\n\n</think>\n\n' -}}
{%- else -%}
{{- '<think>\n' -}}
{%- endif -%}
{%- endif -%}"""


def _build_bytelevel_bpe_tokenizer(*, with_double_nl_merge: bool = True) -> Tokenizer:
    """Build an offline pure-`tokenizers` ByteLevel BPE tokenizer supporting ALL 256 UTF-8 bytes + Qwen markers."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab: dict[str, int] = {ch: i for i, ch in enumerate(alphabet)}
    merges: list[tuple[str, str]] = []
    if with_double_nl_merge:
        # ByteLevel maps '\n' (0x0A) to 'Ċ'
        nl_ch = pre_tokenizers.ByteLevel(add_prefix_space=False).pre_tokenize_str("\n")[0][0]
        vocab[nl_ch + nl_ch] = len(vocab)
        merges.append((nl_ch, nl_ch))

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(
        [
            AddedToken("<|im_start|>", special=True),
            AddedToken("<|im_end|>", special=True),
            AddedToken("<|endoftext|>", special=True),
        ]
    )
    # Match Qwen3.8: <think>, </think>, <tool_call>, </tool_call> are AddedTokens (special=False)
    tok.add_tokens(
        [
            AddedToken("<think>", special=False),
            AddedToken("</think>", special=False),
            AddedToken("<tool_call>", special=False),
            AddedToken("</tool_call>", special=False),
        ]
    )
    return tok


class _ByteChunksTokenizer:
    """Tiny deterministic byte-chunk tokenizer for testing arbitrary multi-token UTF-8 / CJK / U+FFFD splits."""

    def __init__(self, chunks: dict[int, bytes], specials: dict[str, int] | None = None) -> None:
        self._chunks = dict(chunks)
        self._specials = dict(specials or {})

    def encode_ids(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        return list(raw)

    def decode_ids(self, ids, *, skip_special_tokens: bool = False) -> str:  # noqa: ARG002
        out = bytearray()
        for t in ids:
            out.extend(self._chunks[int(t)])
        return bytes(out).decode("utf-8", errors="replace")

    def token_to_id(self, token: str) -> int | None:
        return self._specials.get(token)


# ---------------------------------------------------------------------------
# 1. Chat Template Renderer, Sandbox Security, Fallback & Transformers Parity
# ---------------------------------------------------------------------------


def test_chat_template_generation_ext_sandbox_fallback_and_initial_mode(tmp_path: Path) -> None:
    """Verify {%- generation %}, ImmutableSandboxedEnvironment, fallback loading, effort domain, and initial_mode."""
    # 1. File priority: tokenizer_config.json fallback -> chat_template.jinja override
    tc_path = tmp_path / "tokenizer_config.json"
    tc_path.write_text(
        json.dumps({"chat_template": QWEN38_LIKE_TEMPLATE, "eos_token": "<|im_end|>"}),
        encoding="utf-8",
    )
    assert load_chat_template_source(tmp_path) == QWEN38_LIKE_TEMPLATE

    (tmp_path / "chat_template.jinja").write_text("{{ messages[0].content }}|{{ strftime_now('%Y') }}", encoding="utf-8")
    assert load_chat_template_source(tmp_path).startswith("{{ messages[0].content }}")

    # List-of-dicts chat_template format in tokenizer_config.json
    sub = tmp_path / "list_tc"
    sub.mkdir()
    (sub / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": [{"name": "default", "template": QWEN38_LIKE_TEMPLATE}]}),
        encoding="utf-8",
    )
    assert load_chat_template_source(sub) == QWEN38_LIKE_TEMPLATE

    # 2. Rendering with {%- generation %}, tojson(indent=2), |items, enable_thinking=True vs False
    renderer = ChatTemplateRenderer(QWEN38_LIKE_TEMPLATE, reasoning_effort_default="xhigh")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Read /etc/hostname"},
        {
            "role": "assistant",
            "reasoning_content": "Need read_file",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "/etc/hostname"}}}],
        },
        {"role": "tool", "content": "tpu-host"},
        {"role": "user", "content": "Summarize."},
    ]
    p_think = renderer.render(msgs, tools=tools, enable_thinking=True, reasoning_effort="low")
    assert detect_initial_mode(p_think) == "thinking"
    assert '<function=read_file>\n<parameter=path>\n/etc/hostname\n</parameter>\n</function>' in p_think
    assert '  "name": "read_file"' in p_think  # tojson(indent=2) verified!

    p_nothink = renderer.render(msgs, tools=tools, enable_thinking=False, reasoning_effort="xhigh")
    assert p_nothink.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert detect_initial_mode(p_nothink) == "text"

    # 3. Template raise_exception -> ValueError (HTTP 400); sandbox attack -> SecurityError
    bad_msgs = [{"role": "user", "content": "hi"}, {"role": "system", "content": "late system"}]
    with pytest.raises(ValueError, match="System message must be at the beginning"):
        renderer.render(bad_msgs)

    evil = ChatTemplateRenderer("{{ ''.__class__.__mro__ }}")
    with pytest.raises(jinja2.exceptions.SecurityError):
        evil.render([{"role": "user", "content": "hi"}])

    # 4. resolve_thinking_controls maps Qwen3.8 domain cleanly without ever returning None effort
    assert resolve_thinking_controls({}) == (True, "xhigh", None)
    assert resolve_thinking_controls({"reasoning_effort": "high"}) == (True, "xhigh", None)
    assert resolve_thinking_controls({"reasoning_effort": "minimal"}) == (True, "low", None)
    assert resolve_thinking_controls({"reasoning_effort": "none"}) == (False, "xhigh", None)
    assert resolve_thinking_controls({"thinking": {"type": "disabled"}}) == (False, "xhigh", None)
    assert resolve_thinking_controls({"thinking": {"type": "enabled", "budget_tokens": 1024}}) == (True, "low", 1024)
    assert resolve_thinking_controls({"thinking": {"type": "enabled", "budget_tokens": 4096}}) == (True, "medium", 4096)
    assert resolve_thinking_controls({"thinking": {"type": "enabled", "budget_tokens": 16384}}) == (True, "xhigh", 16384)
    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        resolve_thinking_controls({"reasoning_effort": "turbo"})


@pytest.mark.parity
def test_chat_template_parity_against_transformers() -> None:
    """Exact character-for-character parity between sandboxed ChatTemplateRenderer and HuggingFace transformers."""
    transformers = pytest.importorskip("transformers")
    raw_tok = _build_bytelevel_bpe_tokenizer()
    hf_tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        eos_token="<|im_end|>",
        chat_template=QWEN38_LIKE_TEMPLATE,
    )
    renderer = ChatTemplateRenderer(QWEN38_LIKE_TEMPLATE, eos_token="<|im_end|>")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_cmd",
                "description": "Run command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "timeout": {"type": "integer"}}},
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "You are Qwen."},
        {"role": "user", "content": "Check uptime"},
        {
            "role": "assistant",
            "reasoning_content": "Let's invoke run_cmd.",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "run_cmd", "arguments": {"cmd": "uptime", "timeout": 5}}}
            ],
        },
        {"role": "tool", "content": "up 10 days"},
        {"role": "user", "content": "Great, now explain."},
    ]

    for enable_thinking, effort in [(True, "xhigh"), (True, "low"), (False, "medium")]:
        ours = renderer.render(msgs, tools=tools, enable_thinking=enable_thinking, reasoning_effort=effort)
        ref = hf_tok.apply_chat_template(
            msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=effort,
        )
        assert ours == ref


# ---------------------------------------------------------------------------
# 2. BPE Forced Tool-Choice Prefix & XML Injection Guard
# ---------------------------------------------------------------------------


def test_bpe_forced_tool_choice_merge_and_xml_injection_guard() -> None:
    """Verify canonical ByteLevel BPE `\\n\\n` merge on forced suffix and strict tool_choice validation."""
    tok = TokenizerAdapter(_build_bytelevel_bpe_tokenizer(with_double_nl_merge=True))
    rendered = "<|im_start|>system\nHi<|im_end|>\n<|im_start|>user\nRun<|im_end|>\n<|im_start|>assistant\n<think>\n"
    suffix, seed = build_forced_tool_suffix("read_file", "thinking")
    assert suffix == "\n</think>\n\n<tool_call>\n<function=read_file>\n"
    assert seed == "\n<function=read_file>\n"

    base_ids, full_ids = encode_prompt_with_suffix(tok, rendered, suffix)
    # Must match full-string encoding bit-for-bit (preserving merged `\n\n` token!)
    assert base_ids == tok.encode_ids(rendered)
    assert full_ids == tok.encode_ids(rendered + suffix)
    assert full_ids != tok.encode_ids(rendered) + tok.encode_ids(suffix)

    # In initial_mode="text", NO spurious </think> prefix is added
    suffix_txt, seed_txt = build_forced_tool_suffix("any", "text")
    assert "</think>" not in suffix_txt
    assert suffix_txt == "<tool_call>\n<function=" and seed_txt == "\n<function="

    # tool_choice validation blocks undeclared tools / XML injection
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]
    assert tool_choice_of({"tool_choice": {"type": "tool", "name": "read_file", "disable_parallel_tool_use": True}}, "anthropic", tools) == (
        "read_file",
        True,
    )
    assert tool_choice_of({"tool_choice": "required", "parallel_tool_calls": False}, "openai", tools) == ("any", True)
    with pytest.raises(ValueError, match="not declared"):
        tool_choice_of({"tool_choice": {"type": "tool", "name": "read_file>\n<parameter=x>"}}, "anthropic", tools)
    with pytest.raises(ValueError, match="no tools"):
        tool_choice_of({"tool_choice": {"type": "any"}}, "anthropic", [])


# ---------------------------------------------------------------------------
# 3. TokenStream UTF-8 / Chained CJK / Literal U+FFFD / Truncated Tool Flush
# ---------------------------------------------------------------------------


def test_token_stream_utf8_cjk_chained_literal_fffd_and_truncated_tool_flush() -> None:
    """Verify bounded UTF-8 buffer handles split emoji, chained CJK, literal U+FFFD, and truncated <tool_call>."""
    # 1. Split 4-byte emoji (🚀 = f0 9f 9a 80), chained CJK across 6 tokens, and literal U+FFFD (ef bf bd)
    # "中文測試" in UTF-8:
    # 中 = e4 b8 ad, 文 = e6 96 87, 測 = e6 b8 ac, 試 = e8 a9 a6
    chunks = {
        1: b"\xf0\x9f",       # emoji part 1
        2: b"\x9a",           # emoji part 2
        3: b"\x80",           # emoji part 3 -> 🚀
        10: b"\xe4\xb8",      # 中[0:2]
        11: b"\xad\xe6",      # 中[2] + 文[0]
        12: b"\x96\x87\xe6",  # 文[1:3] + 測[0]
        13: b"\xb8\xac\xe8",  # 測[1:3] + 試[0]
        14: b"\xa9\xa6",      # 試[1:3]
        20: b"\xef\xbf\xbd",  # literal U+FFFD
        30: b"ok",
        90: b"</think>",
        91: b"<tool_call>",
        92: b"</tool_call>",
        93: b"\n<function=ping>\n<parameter=a>\n1\n</parameter>",  # truncated!
        99: b"<|im_end|>",
    }
    tok = TokenizerAdapter(_ByteChunksTokenizer(chunks, {"</think>": 90, "<tool_call>": 91, "</tool_call>": 92}))

    # Emoji split across 3 tokens
    ts = TokenStream(tok, stop_ids={99}, initial_mode="text")
    ev = ts.feed(1) + ts.feed(2) + ts.feed(3) + ts.flush()
    assert "".join(v for k, v in ev if k == "text") == "🚀"

    # Chained CJK across 5 consecutive partial-byte tokens (> max_utf8_buffer=4) -> 0 corruption!
    ts_cjk = TokenStream(tok, stop_ids={99}, initial_mode="text")
    ev_cjk = []
    for tid in (10, 11, 12, 13, 14):
        ev_cjk.extend(ts_cjk.feed(tid))
    ev_cjk.extend(ts_cjk.flush())
    assert "".join(v for k, v in ev_cjk if k == "text") == "中文測試"

    # 4 consecutive literal U+FFFD tokens MUST flush immediately on token #4 (no stall!)
    ts_fffd = TokenStream(tok, stop_ids={99}, initial_mode="text")
    assert ts_fffd.feed(20) == []
    assert ts_fffd.feed(20) == []
    assert ts_fffd.feed(20) == []
    flushed = ts_fffd.feed(20)
    assert flushed == [("text", "\ufffd\ufffd\ufffd\ufffd")]
    assert ts_fffd.feed(30) == [("text", "ok")]

    # Truncated <tool_call> flushed as "text" on flush() (simulating max_tokens)
    ts_trunc = TokenStream(tok, stop_ids={99}, initial_mode="text", enable_tools=True)
    assert ts_trunc.feed(91) == []
    assert ts_trunc.feed(93) == []
    trunc_ev = ts_trunc.flush()
    assert ts_trunc.truncated_tool_call is True
    assert trunc_ev == [("text", "<tool_call>\n<function=ping>\n<parameter=a>\n1\n</parameter>")]

    # enable_tools=False decodes <tool_call> as plain text
    ts_notools = TokenStream(tok, stop_ids={99}, initial_mode="text", enable_tools=False)
    assert ts_notools.feed(91) == [("text", "<tool_call>")]

    # Malformed <tool_call>ok</tool_call> falls back to raw text instead of dropping output
    ts_mal = TokenStream(tok, stop_ids={99}, initial_mode="text", enable_tools=True)
    assert ts_mal.feed(91) == []
    assert ts_mal.feed(30) == []
    assert ts_mal.feed(92) == [("text", "<tool_call>ok</tool_call>")]


# ---------------------------------------------------------------------------
# 4. StopFilter & O(N) qwen3_coder XML Tool-Call Parser
# ---------------------------------------------------------------------------


def test_stop_filter_tiebreak_and_bounds() -> None:
    """Verify incremental StopFilter split across chunks, deterministic tie-breaking, and 16/256 bounds."""
    sf = StopFilter(["END", "EN"])
    out1, hit1 = sf.feed("hello E")
    assert out1 == "hello " and hit1 is None
    out2, hit2 = sf.feed("ND world")
    # Both "END" and "EN" match at index 0 of "END world"; declared order picks "END" deterministically!
    assert out2 == "" and hit2 == "END" and sf.hit == "END"

    sf2 = StopFilter(["STOP"])
    a, h1 = sf2.feed("abcST")
    assert a == "abc" and h1 is None
    assert sf2.flush() == "ST"

    with pytest.raises(ValueError, match="At most 16"):
        StopFilter([f"s{i}" for i in range(17)])
    with pytest.raises(ValueError, match="exceeds maximum 256"):
        StopFilter(["a" * 257])
    with pytest.raises(ValueError, match="must be strings"):
        stops_of({"stop": [123]})


def test_qwen3_coder_xml_parallel_indentation_embedded_tags_union_coercion_and_redos() -> None:
    """Verify O(N) qwen3_coder XML parser on parallel calls, Python indentation, embedded tags, unions, and ReDoS."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "code": {"type": "string"},
                        "mode": {"type": ["integer", "null"]},
                        "strict": {"anyOf": [{"type": "boolean"}, {"type": "string"}]},
                        "count": {"type": "integer"},
                        "meta": {"type": "object"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_test",
                "parameters": {
                    "type": "object",
                    "properties": {"tags": {"type": "array"}, "num_str": {"type": "string"}},
                },
            },
        },
    ]

    py_code = '    def parse():\n        s = "</parameter> and </function> inside string"\n        return s\n'
    payload = (
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\n"
        "server/demo.py\n"
        "</parameter>\n"
        "<parameter=code>\n"
        f"{py_code}\n"
        "</parameter>\n"
        "<parameter=mode>\n"
        "null\n"
        "</parameter>\n"
        "<parameter=strict>\n"
        "True\n"
        "</parameter>\n"
        "<parameter=count>\n"
        "true\n"
        "</parameter>\n"
        "<parameter=meta>\n"
        '{"k": [1, 2]}\n'
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=run_test>\n"
        "<parameter=tags>\n"
        '["unit", "fast"]\n'
        "</parameter>\n"
        "<parameter=num_str>\n"
        "42\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    calls = parse_qwen3_coder_tool_calls(payload, tools=tools, id_prefix="toolu_")
    assert len(calls) == 2
    c0, c1 = calls
    assert c0["id"].startswith("toolu_") and c0["name"] == "write_file"
    assert c0["input"]["path"] == "server/demo.py"
    # Preserves leading 4-space indentation AND trailing newline inside py_code (only 1 outer \n trimmed!)
    assert c0["input"]["code"] == py_code
    assert c0["input"]["mode"] is None
    assert c0["input"]["strict"] is True
    # bool checked before int: "true" MUST NOT be coerced to integer 1!
    assert c0["input"]["count"] == "true"
    assert c0["input"]["meta"] == {"k": [1, 2]}

    assert c1["name"] == "run_test"
    assert c1["input"]["tags"] == ["unit", "fast"]
    assert c1["input"]["num_str"] == "42"  # string schema keeps "42" as str!

    # ReDoS stress test: 10,000 unclosed <parameter=x> tags MUST finish in < 0.05s!
    adversarial = "<tool_call><function=f>" + ("<parameter=x>val" * 10_000) + "</function></tool_call>"
    t0 = time.perf_counter()
    res = parse_qwen3_coder_tool_calls(adversarial, tools=tools)
    dt = time.perf_counter() - t0
    assert len(res) == 1 and res[0]["input"] == {}
    assert dt < 0.05, f"XML parser took {dt:.3f}s on 10k unclosed parameters (ReDoS regression)"


def test_message_normalizers_developer_role_multimodal_and_noise() -> None:
    """Verify developer->system merge, non-mutating deep copy, noise stripping, and multimodal rejection."""
    # OpenAI: developer -> system merge + non-mutating tool_calls arguments parsing
    oa_req = {
        "messages": [
            {"role": "developer", "content": "x-anthropic-billing-header: abc\nRule 1"},
            {"role": "system", "content": "Rule 2"},
            {"role": "user", "content": "Hi <total_tokens>50</total_tokens>"},
            {
                "role": "assistant",
                "content": None,
                "reasoning": "thought",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}],
            },
        ]
    }
    msgs, _ = openai_to_messages(oa_req)
    assert msgs[0] == {"role": "system", "content": "Rule 1\n\nRule 2"}
    assert msgs[1] == {"role": "user", "content": "Hi"}
    assert msgs[2]["reasoning_content"] == "thought"
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == {"a": 1}
    # Original caller dict NOT mutated
    assert oa_req["messages"][3]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'

    # Anthropic: redacted_thinking ignored, empty user kept after stripping, multimodal inside tool_result rejected
    an_req = {
        "system": [{"type": "text", "text": "x-anthropic-billing-header: zz\nSys"}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "<total_tokens>10</total_tokens>"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "thinking", "thinking": "plan"},
                    {"type": "text", "text": "done"},
                ],
            },
        ],
    }
    a_msgs, _ = anthropic_to_messages(an_req)
    assert a_msgs[0] == {"role": "system", "content": "Sys"}
    assert a_msgs[1] == {"role": "user", "content": ""}
    assert a_msgs[2] == {"role": "assistant", "content": "done", "reasoning_content": "plan"}

    with pytest.raises(ValueError, match="Multimodal"):
        anthropic_to_messages(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "1", "content": [{"type": "image", "source": {}}]}
                        ],
                    }
                ]
            }
        )
    with pytest.raises(ValueError, match="Multimodal"):
        openai_to_messages({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]})


def test_turn2_exact_prefix_cache_roundtrip() -> None:
    """Verify P0-1: Turn-1 TokenStream output echoed on Turn 2 reproduces bit-exact Turn-1 token prefix."""
    tok = TokenizerAdapter(_build_bytelevel_bpe_tokenizer(with_double_nl_merge=True))
    im_end = tok.token_to_id("<|im_end|>")
    assert im_end is not None
    renderer = ChatTemplateRenderer(QWEN38_LIKE_TEMPLATE, eos_token="<|im_end|>")
    tools_an = [{"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]

    # Turn 1 prompt (Anthropic)
    an_t1 = {"system": "Be concise", "messages": [{"role": "user", "content": "Inspect a.py"}], "tools": tools_an}
    msgs_t1, tools_t1 = anthropic_to_messages(an_t1)
    rendered_t1 = renderer.render(msgs_t1, tools=tools_t1, add_generation_prompt=True, enable_thinking=True)

    # Simulated Qwen3.8 Turn-1 generation: thinking + \n</think>\n\n + 2 parallel tool calls + \n<|im_end|>
    raw_gen = (
        "Let me read both files.\n</think>\n\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>\n<|im_end|>"
    )
    gen_ids = tok.encode_ids(raw_gen)
    ts = TokenStream(tok, stop_ids={im_end}, tools=tools_t1, initial_mode="thinking", enable_tools=True)
    events = [ev for tid in gen_ids for ev in ts.feed(tid)] + ts.flush()
    thinking = "".join(v for k, v in events if k == "thinking")
    text = "".join(v for k, v in events if k == "text")
    calls = [v for k, v in events if k == "tool"]
    assert thinking == "Let me read both files."
    assert text == ""  # ZERO spurious "\n\n" or "\n" text blocks!
    assert len(calls) == 2

    # Turn 2: Claude Code echoes Turn-1 thinking + tool_use blocks + tool_result
    an_t2 = {
        "system": "Be concise",
        "tools": tools_an,
        "messages": [
            {"role": "user", "content": "Inspect a.py"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking, "signature": ""},
                    {"type": "tool_use", "id": calls[0]["id"], "name": calls[0]["name"], "input": calls[0]["input"]},
                    {"type": "tool_use", "id": calls[1]["id"], "name": calls[1]["name"], "input": calls[1]["input"]},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": calls[0]["id"], "content": "print(1)"}],
            },
        ],
    }
    msgs_t2, tools_t2 = anthropic_to_messages(an_t2)
    rendered_t2 = renderer.render(msgs_t2, tools=tools_t2, add_generation_prompt=True, enable_thinking=True)
    expected_prefix = rendered_t1 + raw_gen + "\n"
    assert rendered_t2.startswith(expected_prefix)
    t1_full_ids = tok.encode_ids(expected_prefix)
    t2_ids = tok.encode_ids(rendered_t2)
    assert t2_ids[: len(t1_full_ids)] == t1_full_ids


def test_nullable_union_string_coercion_embedded_tool_call_and_json_depth() -> None:
    """Verify P0-2 (nullable/union string quotes), P0-5/CAL-003 (embedded </tool_call>), and SEC-002 (JSON depth)."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "old_string": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "nullable_str": {"type": ["string", "null"]},
                        "mode": {"enum": ["true", "42"]},
                        "untyped": {},
                        "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    },
                },
            },
        }
    ]
    xml = (
        "<tool_call>\n<function=edit_file>\n"
        '<parameter=old_string>\n"hello"\n</parameter>\n'
        '<parameter=nullable_str>\n"escaped\\nquote"\n</parameter>\n'
        "<parameter=mode>\ntrue\n</parameter>\n"
        '<parameter=untyped>\n"keep_quotes"\n</parameter>\n'
        "<parameter=count>\n7\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    calls = parse_qwen3_coder_tool_calls(xml, tools=tools)
    assert len(calls) == 1
    assert calls[0]["input"]["old_string"] == '"hello"'
    assert calls[0]["input"]["nullable_str"] == '"escaped\\nquote"'
    assert calls[0]["input"]["mode"] == "true"
    assert calls[0]["input"]["untyped"] == '"keep_quotes"'
    assert calls[0]["input"]["count"] == 7

    # Embedded </tool_call> and </function>\n</tool_call> inside source code + O(N) DoS check
    embedded = (
        "<tool_call>\n<function=write_file>\n<parameter=code>\n"
        + ('s = "</tool_call>"\n' * 2000)
        + 't = "</function>\n</tool_call>"\n'
        + "</parameter>\n</function>\n</tool_call>"
    )
    t0 = time.perf_counter()
    emb_calls = parse_qwen3_coder_tool_calls(embedded)
    dt = time.perf_counter() - t0
    assert len(emb_calls) == 1 and emb_calls[0]["name"] == "write_file"
    assert 't = "</function>\n</tool_call>"' in emb_calls[0]["input"]["code"]
    assert dt < 0.25

    # SEC-002: deep JSON nesting raises ValueError (not RecursionError)
    deep_json = ("[" * 100) + "1" + ("]" * 100)
    with pytest.raises(ValueError, match="nesting depth"):
        strict_json_loads(deep_json)
    huge_deep_json = ("[" * 10000) + "1" + ("]" * 10000)
    with pytest.raises(ValueError, match="nesting depth"):
        strict_json_loads(huge_deep_json)

    # Deeply nested anyOf schema does NOT raise RecursionError
    schema: dict[str, Any] = {"type": "string"}
    for _ in range(1200):
        schema = {"anyOf": [schema]}
    deep_tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"x": schema}}}}]
    deep_calls = parse_qwen3_coder_tool_calls("<function=f><parameter=x>\n\"ok\"\n</parameter></function>", tools=deep_tools)
    assert deep_calls[0]["input"]["x"] == '"ok"'


def test_token_stream_cjk_compaction_and_string_tag_fallbacks() -> None:
    """Verify TST-002/P1-8: >4 chained split CJK tokens trigger buffer compaction, plus None tag-ID fallbacks."""

    class _NoSpecialTagTokenizer:
        """Tokenizer with NO dedicated </think>, <tool_call>, or </tool_call> token IDs."""

        def __init__(self, inner: TokenizerAdapter) -> None:
            self._inner = inner

        def encode_ids(self, text: str) -> list[int]:
            return self._inner.encode_ids(text)

        def decode_ids(self, ids, *, skip_special_tokens: bool = False) -> str:
            return self._inner.decode_ids(ids, skip_special_tokens=skip_special_tokens)

        def token_to_id(self, _token: str) -> int | None:
            return None

    # 1. 8 chained split-byte CJK tokens: token i+1 completes char i and starts char i+1 (forces pop(0) compaction!)
    class _ChainedCJKTok:
        def __init__(self) -> None:
            # 8 CJK chars (3 UTF-8 bytes each = 24 bytes), split at offsets [2, 5, 8, 11, 14, 17, 20, 23, 24]
            self.raw = "你好世界中文测试".encode("utf-8")
            self.slices = [
                self.raw[0:2],
                self.raw[2:5],
                self.raw[5:8],
                self.raw[8:11],
                self.raw[11:14],
                self.raw[14:17],
                self.raw[17:20],
                self.raw[20:23],
                self.raw[23:24],
            ]

        def decode_ids(self, ids, *, skip_special_tokens: bool = False) -> str:
            return b"".join(self.slices[i] for i in ids).decode("utf-8", errors="replace")

        def token_to_id(self, _token: str) -> int | None:
            return None

    cjk_tok = TokenizerAdapter(_ChainedCJKTok())
    ts_cjk = TokenStream(cjk_tok, initial_mode="text", enable_tools=False, max_utf8_buffer=3)
    out_chars = []
    for tid in range(9):
        for k, v in ts_cjk.feed(tid):
            if k == "text":
                out_chars.append(v)
        assert len(ts_cjk._dec._buf) <= 3
    for k, v in ts_cjk.flush():
        if k == "text":
            out_chars.append(v)
    assert "".join(out_chars) == "你好世界中文测试"

    # 2. String-tag fallbacks when think_end_id=tool_start_id=tool_end_id=None (with embedded </tool_call>)
    base_bpe = TokenizerAdapter(_build_bytelevel_bpe_tokenizer(with_double_nl_merge=False))
    raw_tok = TokenizerAdapter(_NoSpecialTagTokenizer(base_bpe))
    ts_fb = TokenStream(raw_tok, initial_mode="thinking", enable_tools=True)
    assert ts_fb.think_end_id is None and ts_fb.tool_start_id is None and ts_fb.tool_end_id is None
    stream_text = (
        "reason\n</think>\n\nHello "
        '<tool_call>\n<function=save>\n<parameter=code>\nx = "</tool_call>"\n</parameter>\n</function>\n</tool_call>\n'
    )
    ev_fb = [ev for tid in base_bpe.encode_ids(stream_text) for ev in ts_fb.feed(tid)] + ts_fb.flush()
    assert "".join(v for k, v in ev_fb if k == "thinking") == "reason"
    assert "".join(v for k, v in ev_fb if k == "text") == "Hello "
    tool_evs = [v for k, v in ev_fb if k == "tool"]
    assert len(tool_evs) == 1 and tool_evs[0]["input"]["code"] == 'x = "</tool_call>"'


def test_thinking_controls_output_config_max_and_normalizer_edges(tmp_path: Path) -> None:
    """Verify P1-1/P1-4/P1-5/P1-6/P1-7/P2-3/P2-4 across thinking controls, normalizers, and template renderer."""
    # P1-1: Anthropic output_config.effort + "max" -> "xhigh" + top-level enable_thinking
    assert resolve_thinking_controls({"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}) == (
        True,
        "low",
        None,
    )
    assert resolve_thinking_controls({"output_config": {"effort": "max"}}) == (True, "xhigh", None)
    assert resolve_thinking_controls({"enable_thinking": False}) == (False, "xhigh", None)
    with pytest.raises(ValueError, match="output_config"):
        resolve_thinking_controls({"output_config": "bad"})

    # P1-4 + P1-5: tool_result preserves verbatim code (no noise stripping!) and tags is_error=True
    code_with_markers = "x-anthropic-billing-header: keep_in_code\n<total_tokens>42</total_tokens>"
    a_msgs, _ = anthropic_to_messages(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": code_with_markers},
                        {"type": "tool_result", "tool_use_id": "t2", "is_error": True, "content": "exit 1"},
                    ],
                }
            ]
        }
    )
    assert a_msgs[0]["content"] == code_with_markers
    assert a_msgs[1]["content"] == "[ERROR]\nexit 1"

    # P1-4 + P1-6: OpenAI mid-conversation developer -> user (renders cleanly) and role='tool' untouched
    renderer = ChatTemplateRenderer(QWEN38_LIKE_TEMPLATE, eos_token="<|im_end|>")
    o_msgs, _ = openai_to_messages(
        {
            "messages": [
                {"role": "developer", "content": "Lead sys"},
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "c1", "content": code_with_markers},
                {"role": "developer", "content": "Mid sandbox update"},
            ]
        }
    )
    assert [m["role"] for m in o_msgs] == ["system", "user", "tool", "user"]
    assert o_msgs[2]["content"] == code_with_markers
    rendered = renderer.render(o_msgs, add_generation_prompt=True)
    assert "Mid sandbox update" in rendered

    # P1-7 / P2-3 / P2-4: strict tool validation, None fields != "None", "file" rejected, dict bos/eos, positional tojson
    with pytest.raises(ValueError):
        openai_to_messages({"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": 123}}]})
    with pytest.raises(ValueError):
        anthropic_to_messages({"messages": [{"role": "user", "content": "hi"}], "tools": [{"name": ""}]})
    with pytest.raises(ValueError, match="Multimodal"):
        openai_to_messages({"messages": [{"role": "user", "content": [{"type": "file", "file": {}}]}]})
    _, a_tools = anthropic_to_messages(
        {"messages": [{"role": "user", "content": "hi"}], "tools": [{"name": "ping", "description": None}]}
    )
    assert a_tools[0]["function"]["description"] == ""

    tc_dir = tmp_path / "dict_tok"
    tc_dir.mkdir()
    (tc_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": {"content": "<BOS>"},
                "eos_token": {"content": "<EOS>"},
                "chat_template": "{{ bos_token }}{{ {'a': 1} | tojson(2) }}{{ eos_token }}",
            }
        ),
        encoding="utf-8",
    )
    r_dict = ChatTemplateRenderer.from_model_dir(tc_dir)
    assert r_dict.bos_token == "<BOS>" and r_dict.eos_token == "<EOS>"
    assert '{\n  "a": 1\n}' in r_dict.render([{"role": "user", "content": "x"}])


# ---------------------------------------------------------------------------
# 5. Hardened HTTP / SSE Server Tests (`server/api.py`)
# ---------------------------------------------------------------------------


class _FakeDevice:
    def memory_stats(self) -> dict[str, int]:
        return {}


class _FakeCfg:
    num_hidden_layers = 4
    max_len = 512
    vocab_size = 512


class _FakeMesh:
    class _DevArr:
        flat = [_FakeDevice()]

    devices = _DevArr()


class _FakeEngine:
    cfg = _FakeCfg()
    mesh = _FakeMesh()


class _FakeScheduler:
    """Lightweight deterministic scheduler exercising every HTTP/SSE branch without JAX/TPU overhead."""

    def __init__(self, tok: TokenizerAdapter, stop_ids: set[int]) -> None:
        self.eng = _FakeEngine()
        self.tok = tok
        self.stop_ids = frozenset(stop_ids)
        self.max_streams = 2
        self.max_sets = 3
        self.max_queue = 4
        self.piece = 64
        self.prefill_buckets = (64, 128)
        self.active: list[Any] = []
        self.pending: list[Any] = []
        self.live: dict[int, Any] = {}
        self.state: dict[str, Any] = {"steps": 1}

        # Scriptable behaviors for tests
        self.next_text: str = "thought</think>Hello world"
        self.next_reused: int = 0
        self.next_stop_reason: str = "stop"
        self.next_submit_error: BaseException | None = None
        self.next_stream_error: BaseException | None = None
        self.prefill_delay_s: float = 0.0
        self.token_delay_s: float = 0.0
        self.last_request: Request | None = None
        self.cancelled_event = threading.Event()
        self.free_gb_calls: int = 0

    def free_gb(self) -> float:
        self.free_gb_calls += 1
        return float("inf")

    def reset(self) -> None:
        self.next_text = "thought</think>Hello world"
        self.next_reused = 0
        self.next_stop_reason = "stop"
        self.next_submit_error = None
        self.next_stream_error = None
        self.prefill_delay_s = 0.0
        self.token_delay_s = 0.0
        self.last_request = None
        self.cancelled_event.clear()

    def submit(self, req: Request) -> Request:
        self.last_request = req
        if self.next_submit_error is not None:
            err = self.next_submit_error
            self.next_submit_error = None
            req.error = err
            req.stop_reason = "queue_full" if isinstance(err, QueueFullError) else "error"
            req.done.set()
            if req.on_done:
                req.on_done()
            return req

        out_ids = self.tok.encode_ids(self.next_text)
        reused = self.next_reused
        reason = self.next_stop_reason
        stream_err = self.next_stream_error
        self.next_stream_error = None
        p_delay = self.prefill_delay_s
        t_delay = self.token_delay_s

        def _worker() -> None:
            if p_delay > 0.0:
                time.sleep(p_delay)
            req.reused = reused
            if stream_err is not None and not out_ids:
                req.error = stream_err
                req.stop_reason = "error"
                req.done.set()
                if req.on_done:
                    req.on_done()
                return
            for idx, tid in enumerate(out_ids):
                if req.cancelled:
                    self.cancelled_event.set()
                    req.stop_reason = "cancelled"
                    break
                if t_delay > 0.0:
                    time.sleep(t_delay)
                if stream_err is not None and idx == 1:
                    req.error = stream_err
                    req.stop_reason = "error"
                    break
                req.out.append(tid)
                if req.on_token:
                    req.on_token(tid)
            if req.stop_reason is None:
                req.stop_reason = reason
            req.done.set()
            if req.on_done:
                req.on_done()

        threading.Thread(target=_worker, daemon=True).start()
        return req


@pytest.fixture()
def live_http_server():
    tok = TokenizerAdapter(_build_bytelevel_bpe_tokenizer())
    im_end = tok.token_to_id("<|im_end|>")
    assert im_end is not None
    sched = _FakeScheduler(tok, {im_end})
    renderer = ChatTemplateRenderer(QWEN38_LIKE_TEMPLATE, eos_token="<|im_end|>")
    ctx = ServerContext(
        sched,
        tok,
        renderer,
        model_name="qwen3.8-27b",
        api_key="sk-secret-key",
        keepalive_s=0.08,
        socket_timeout_s=5.0,
        max_body_bytes=4096,
        log=lambda *_: None,
    )
    srv = create_server(ctx, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield port, sched, ctx
    finally:
        srv.shutdown()
        srv.server_close()


def _raw_http_exchange(port: int, payload: bytes, *, half_close: bool = False) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
        s.sendall(payload)
        if half_close:
            s.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            part = s.recv(65536)
            if not part:
                break
            chunks.append(part)
    raw = b"".join(chunks)
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        k, _, v = line.partition(":")
        headers[k.strip().lower()] = v.strip()
    return status, headers, body


def _parse_sse(raw: bytes) -> list[tuple[str | None, str]]:
    events: list[tuple[str | None, str]] = []
    cur_ev: str | None = None
    for line in raw.decode("utf-8").splitlines():
        if line.startswith(":"):
            events.append(("comment", line))
        elif line.startswith("event:"):
            cur_ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            events.append((cur_ev, line.split(":", 1)[1].strip()))
            cur_ev = None
    return events


def _post_json(
    port: int, path: str, obj: dict[str, Any], hdrs: dict[str, str]
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request("POST", path, body=json.dumps(obj).encode("utf-8"), headers=hdrs)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def test_http_api_auth_chunked_smuggling_limits_and_health(live_http_server) -> None:
    """Verify public /health, auth, HEAD no-body, chunked RFC 9112, CWE-444, JSON depth, temperature & fail-open guard."""
    port, _sched, ctx = live_http_server

    # 1. GET /health is public and emits valid strict JSON (hbm_free_gb is None on CPU, NOT Infinity!)
    code, hdrs, body = _raw_http_exchange(port, b"GET /health HTTP/1.0\r\nHost: localhost\r\n\r\n")
    assert code == 200 and "content-length" in hdrs
    health = json.loads(body.decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))
    assert health["status"] == "ok" and health["hbm_free_gb"] is None and health["layers"] == 4

    # Prefix-only path /healthfoo MUST be 404 (exact routing!)
    code, _, _ = _raw_http_exchange(port, b"GET /healthfoo HTTP/1.0\r\nHost: localhost\r\n\r\n")
    assert code == 404

    # 2. GET /v1/models requires auth; non-ASCII key returns 401 (never 500 TypeError!)
    code, _, _ = _raw_http_exchange(port, b"GET /v1/models HTTP/1.0\r\nHost: localhost\r\n\r\n")
    assert code == 401
    code, _, _ = _raw_http_exchange(
        port, "GET /v1/models HTTP/1.0\r\nAuthorization: Bearer héllo\r\n\r\n".encode("latin-1")
    )
    assert code == 401
    for auth_hdr in (b"Authorization: bearer sk-secret-key", b"x-api-key: sk-secret-key"):
        code, _, body = _raw_http_exchange(port, b"GET /v1/models HTTP/1.0\r\n" + auth_hdr + b"\r\n\r\n")
        assert code == 200 and json.loads(body)["data"][0]["id"] == "qwen3.8-27b"

    # 3. Unsupported method -> JSON 405; HEAD -> 405 with empty body (RFC 9110 §9.3.2)
    code, _, body = _raw_http_exchange(port, b"PUT /v1/models HTTP/1.0\r\n\r\n")
    assert code == 405 and "error" in json.loads(body)
    code, hdrs, body = _raw_http_exchange(port, b"HEAD /health HTTP/1.0\r\n\r\n")
    assert code == 405 and body == b"" and hdrs.get("allow") == "GET, POST"

    # 4. Transfer-Encoding: chunked (with extensions + trailers) on /v1/messages/count_tokens
    req_json = json.dumps(
        {
            "system": "x-anthropic-billing-header: strip_me\nClean system",
            "messages": [{"role": "user", "content": "Hello <total_tokens>99</total_tokens>"}],
        }
    ).encode("utf-8")
    half = len(req_json) // 2
    chunked = (
        f"{half:x};ext=foo\r\n".encode("ascii")
        + req_json[:half]
        + b"\r\n"
        + f"{len(req_json) - half:x}\r\n".encode("ascii")
        + req_json[half:]
        + b"\r\n0\r\nX-Trailer: ok\r\n\r\n"
    )
    code, _, body = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nHost: localhost\r\nx-api-key: sk-secret-key\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
        + chunked,
    )
    assert code == 200
    tok_count_dirty = json.loads(body)["input_tokens"]
    assert tok_count_dirty > 0

    clean_json = json.dumps({"system": "Clean system", "messages": [{"role": "user", "content": "Hello"}]}).encode()
    code, _, body_clean = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.0\r\nx-api-key: sk-secret-key\r\n"
        + f"Content-Length: {len(clean_json)}\r\n\r\n".encode()
        + clean_json,
    )
    assert code == 200 and json.loads(body_clean)["input_tokens"] == tok_count_dirty

    # 5. CWE-444 smuggling, malformed chunked framing/trailers/EOF, 413 limits, NaN/bool/depth/temp -> 400
    bad_requests_400 = [
        # Both TE + CL
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\n"
        b"Transfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}",
        # Duplicate Content-Length
        b"POST /v1/messages/count_tokens HTTP/1.0\r\nx-api-key: sk-secret-key\r\n"
        b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
        # Negative / non-digit Content-Length
        b"POST /v1/messages/count_tokens HTTP/1.0\r\nx-api-key: sk-secret-key\r\nContent-Length: -5\r\n\r\n",
        # Unsupported TE
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\n"
        b"Transfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n",
        # Malformed hex / leading whitespace in chunk size (RFC 9112)
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\nTransfer-Encoding: chunked\r\n\r\nZZZZ\r\n",
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\nTransfer-Encoding: chunked\r\n\r\n 2\r\n{}\r\n0\r\n\r\n",
        # Chunk data missing trailing CRLF
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}XX0\r\n\r\n",
        # > 64 trailer lines
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n"
        + (b"X-T: 1\r\n" * 70)
        + b"\r\n",
    ]
    for raw_bad in bad_requests_400:
        code, _, _ = _raw_http_exchange(port, raw_bad)
        assert code == 400
    # Chunked unexpected EOF (client half-closes write side mid-chunk -> immediate 400)
    code, _, _ = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab",
        half_close=True,
    )
    assert code == 400

    # Content-Length & chunked > max_body_bytes (4096) -> 413
    code, _, _ = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.0\r\nx-api-key: sk-secret-key\r\nContent-Length: 99999\r\n\r\n",
    )
    assert code == 413
    code, _, _ = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n2000\r\n" + (b"a" * 16),
    )
    assert code == 413

    # NaN, bool numerics, string stream="false", temperature=1e40 overflow, deep JSON -> 400
    deep_payload = (b'{"messages":[{"role":"user","content":"hi"}],"extra":' + (b"[" * 70) + b"1" + (b"]" * 70) + b"}")
    for bad_body in (
        b'{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}',
        b'{"messages":[{"role":"user","content":"hi"}],"temperature":true}',
        b'{"messages":[{"role":"user","content":"hi"}],"temperature":1e40}',
        b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}',
        b'{"messages":[{"role":"user","content":"hi"}],"stream":"false"}',
        deep_payload,
    ):
        code, _, _ = _raw_http_exchange(
            port,
            b"POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer sk-secret-key\r\n"
            + f"Content-Length: {len(bad_body)}\r\n\r\n".encode()
            + bad_body,
        )
        assert code == 400

    # Unknown POST route returns 404 BEFORE reading body
    code, _, _ = _raw_http_exchange(
        port,
        b"POST /v1/nonexistent HTTP/1.0\r\nAuthorization: Bearer sk-secret-key\r\nContent-Length: 999999\r\n\r\n",
    )
    assert code == 404

    # Non-loopback bind without api_key refused by default (SEC-004)
    unauth_ctx = ServerContext(ctx.scheduler, ctx.tokenizer, ctx.renderer, api_key="", log=lambda *_: None)
    with pytest.raises(ValueError, match="non-loopback"):
        create_server(unauth_ctx, host="0.0.0.0", port=0)


def test_http_api_slowloris_408_headers_body_and_connection_cap() -> None:
    """Verify SEC-001/P0-3/TST-001: header Slowloris 408, trickle body Slowloris 408, and max_connections=2 cap."""
    tok = TokenizerAdapter(_build_bytelevel_bpe_tokenizer())
    im_end = tok.token_to_id("<|im_end|>")
    assert im_end is not None
    sched = _FakeScheduler(tok, {im_end})
    renderer = ChatTemplateRenderer(QWEN38_LIKE_TEMPLATE, eos_token="<|im_end|>")
    ctx = ServerContext(
        sched,
        tok,
        renderer,
        api_key="sk-slow",
        header_timeout_s=0.18,
        socket_timeout_s=0.18,
        max_connections=2,
        log=lambda *_: None,
    )
    srv = create_server(ctx, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Header trickle Slowloris -> HTTP 408 timeout_error
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as s:
            s.sendall(b"GET /health HTTP/1.0\r\nX-Slow: ")
            for _ in range(6):
                time.sleep(0.05)
                try:
                    s.sendall(b"a")
                except OSError:
                    break
            resp = s.recv(4096)
            assert b"408" in resp and b"timeout_error" in resp

        # 2. Body trickle Slowloris (would bypass BufferedReader.read!) -> HTTP 408 timeout_error
        with socket.create_connection(("127.0.0.1", port), timeout=2.0) as s:
            s.sendall(
                b"POST /v1/messages/count_tokens HTTP/1.0\r\nx-api-key: sk-slow\r\nContent-Length: 500\r\n\r\n"
            )
            for _ in range(8):
                time.sleep(0.04)
                try:
                    s.sendall(b" ")
                except OSError:
                    break
            resp = s.recv(4096)
            assert b"408" in resp and b"timeout_error" in resp

        # 3. Connection semaphore saturation (max_connections=2) -> 3rd connection immediately gets 503
        holders = [socket.create_connection(("127.0.0.1", port), timeout=2.0) for _ in range(2)]
        try:
            for h in holders:
                h.sendall(b"GET /health HTTP/1.0\r\nX-Hold: ")
            time.sleep(0.03)
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as extra:
                extra.sendall(b"GET /health HTTP/1.0\r\n\r\n")
                resp = extra.recv(4096)
                assert b"503" in resp and b"overloaded_error" in resp
        finally:
            for h in holders:
                h.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_api_concurrent_health_and_state_mutation(live_http_server) -> None:
    """Verify SEC-003/P1-2: concurrent /health polling under rapid sched.state mutation is race-free and TTL-cached."""
    port, sched, _ctx = live_http_server
    stop = threading.Event()
    errors: list[BaseException] = []

    def _mutator() -> None:
        i = 0
        while not stop.is_set():
            sched.state[f"k_{i % 64}"] = i
            if i % 5 == 0:
                sched.state.pop(f"k_{(i - 10) % 64}", None)
            i += 1

    def _poller() -> None:
        try:
            for _ in range(15):
                code, _, body = _raw_http_exchange(port, b"GET /health HTTP/1.0\r\n\r\n")
                assert code == 200 and json.loads(body)["status"] == "ok"
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    sched.free_gb_calls = 0
    m_th = threading.Thread(target=_mutator, daemon=True)
    m_th.start()
    pollers = [threading.Thread(target=_poller, daemon=True) for _ in range(6)]
    for p in pollers:
        p.start()
    for p in pollers:
        p.join(timeout=10.0)
    stop.set()
    m_th.join(timeout=2.0)

    assert not errors
    # TTL cache prevents 90 concurrent /health hits from hammering free_gb() 90 times
    assert sched.free_gb_calls <= 2


def test_http_api_openai_chat_and_completions_parity(live_http_server) -> None:
    """Verify OpenAI chat JSON/SSE (tools, parallel=False, stop, n=2, temp clamp) and /v1/completions parity."""
    port, sched, _ctx = live_http_server
    hdr_oa = {"Authorization": "Bearer sk-secret-key", "Content-Type": "application/json"}

    # 1. Chat JSON: null temperature -> default 1.0, top_k=0 -> 0, cached_tokens, sub-1e-6 clamped to 0.0
    sched.reset()
    sched.next_text = "plan\n</think>\n\nAnswer!<|im_end|>"
    sched.next_reused = 5
    code, _, raw = _post_json(
        port,
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 32, "temperature": None, "top_k": 0},
        hdr_oa,
    )
    assert code == 200
    oa_res = json.loads(raw)
    assert sched.last_request is not None and sched.last_request.temperature == 1.0 and sched.last_request.top_k == 0
    assert oa_res["choices"][0]["message"]["reasoning_content"] == "plan"
    assert oa_res["choices"][0]["message"]["content"] == "Answer!"
    assert oa_res["usage"]["prompt_tokens_details"]["cached_tokens"] == 5

    # Sub-1e-6 temperature clamped to greedy 0.0 (P1-3)
    sched.reset()
    code, _, _ = _post_json(
        port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "temperature": 1e-9}, hdr_oa
    )
    assert code == 200 and sched.last_request is not None and sched.last_request.temperature == 0.0

    # n=2 rejected with 400
    code, _, _ = _post_json(
        port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "n": 2}, hdr_oa
    )
    assert code == 400

    # 2. Chat SSE: include_usage=True, tool_calls, parallel_tool_calls=False, X-Accel-Buffering: no
    sched.reset()
    sched.next_reused = 5
    sched.next_text = (
        "think\n</think>\n\n"
        "<tool_call>\n<function=ping>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=ping>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"
    )
    tools_oa = [
        {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}}
    ]
    code, hdrs, raw = _post_json(
        port,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools_oa,
            "parallel_tool_calls": False,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        hdr_oa,
    )
    assert code == 200 and hdrs["content-type"].startswith("text/event-stream") and hdrs.get("x-accel-buffering") == "no"
    sse_oa = _parse_sse(raw)
    assert sse_oa[-1] == (None, "[DONE]")
    usage_chunk = json.loads(sse_oa[-2][1])
    assert usage_chunk["choices"] == [] and usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"] == 5
    tool_chunks = [
        obj
        for _, d in sse_oa
        if d != "[DONE]"
        for obj in [json.loads(d)]
        if obj["choices"] and "tool_calls" in obj["choices"][0]["delta"]
    ]
    assert len(tool_chunks) == 1 and tool_chunks[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "ping"

    # 3. Chat HTTP stop sequence
    sched.reset()
    sched.next_text = "plan\n</think>\n\nHello STOP world"
    code, _, raw = _post_json(
        port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stop": ["STOP"]}, hdr_oa
    )
    assert code == 200 and json.loads(raw)["choices"][0]["message"]["content"] == "Hello "

    # 4. /v1/completions JSON (echo, list[str], list[int]) + SSE (include_usage) + batch rejection
    sched.reset()
    sched.next_text = "world"
    code, _, raw = _post_json(
        port, "/v1/completions", {"prompt": ["hello "], "max_tokens": 8, "echo": True, "stream": False}, hdr_oa
    )
    assert code == 200 and json.loads(raw)["choices"][0]["text"] == "hello world"

    code, _, raw = _post_json(
        port,
        "/v1/completions",
        {"prompt": [1, 2, 3], "max_tokens": 8, "stream": True, "stream_options": {"include_usage": True}},
        hdr_oa,
    )
    assert code == 200
    sse_cmpl = _parse_sse(raw)
    assert sse_cmpl[-1] == (None, "[DONE]")
    assert json.loads(sse_cmpl[-2][1])["usage"]["prompt_tokens"] == 3

    code, _, _ = _post_json(port, "/v1/completions", {"prompt": ["a", "b"], "max_tokens": 4}, hdr_oa)
    assert code == 400


def test_http_api_anthropic_sse_tools_forced_choice_and_budget(live_http_server) -> None:
    """Verify Anthropic SSE (pings, signature, empty-EOS, tools), forced tool_choice, budget wiring & stop_reason."""
    port, sched, _ctx = live_http_server
    hdr_an = {"x-api-key": "sk-secret-key", "Content-Type": "application/json"}
    tools_an = [{"name": "ping", "input_schema": {"type": "object", "properties": {"n": {"type": "integer"}}}}]

    # 1. Lazy message_start, : keep-alive pre-start, event: ping post-start, signature: "" + signature_delta, parallel tools
    sched.reset()
    sched.prefill_delay_s = 0.12
    sched.token_delay_s = 0.02
    sched.next_reused = 4
    sched.next_text = (
        "step1\n</think>\n\n"
        "<tool_call>\n<function=ping>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=ping>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"
    )
    code, hdrs, raw = _post_json(
        port,
        "/v1/messages?beta=true",
        {"messages": [{"role": "user", "content": "ping twice"}], "tools": tools_an, "max_tokens": 64, "stream": True},
        hdr_an,
    )
    sched.reset()
    assert code == 200 and hdrs.get("x-accel-buffering") == "no"
    sse_an = _parse_sse(raw)
    assert any(ev == "comment" for ev, _ in sse_an)
    assert any(ev == "ping" for ev, _ in sse_an)
    msg_starts = [json.loads(d) for ev, d in sse_an if ev == "message_start"]
    assert len(msg_starts) == 1
    u_start = msg_starts[0]["message"]["usage"]
    assert u_start["cache_read_input_tokens"] == 4
    assert u_start["input_tokens"] == len(sched.last_request.prompt) - 4 if sched.last_request else True
    think_starts = [json.loads(d) for ev, d in sse_an if ev == "content_block_start" and '"thinking"' in d]
    assert think_starts[0]["content_block"]["signature"] == ""
    assert len([d for ev, d in sse_an if ev == "content_block_delta" and '"signature_delta"' in d]) == 1
    assert len([d for ev, d in sse_an if ev == "content_block_start" and '"tool_use"' in d]) == 2
    assert json.loads([d for ev, d in sse_an if ev == "message_delta"][-1])["delta"]["stop_reason"] == "tool_use"

    # 2. disable_parallel_tool_use=True stops cleanly after 1st tool_use
    sched.reset()
    sched.next_text = (
        "step1\n</think>\n\n"
        "<tool_call>\n<function=ping>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=ping>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"
    )
    code, _, raw = _post_json(
        port,
        "/v1/messages",
        {
            "messages": [{"role": "user", "content": "ping once"}],
            "tools": tools_an,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "max_tokens": 64,
        },
        hdr_an,
    )
    assert code == 200
    an_single = json.loads(raw)
    assert an_single["stop_reason"] == "tool_use"
    assert len([b for b in an_single["content"] if b["type"] == "tool_use"]) == 1
    assert not any(b["type"] == "text" for b in an_single["content"])

    # 3. Forced tool_choice over HTTP (disarms thinking budget) + thinking.budget_tokens wires Request.budget
    sched.reset()
    sched.next_text = "<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>"
    code, _, raw = _post_json(
        port,
        "/v1/messages",
        {
            "messages": [{"role": "user", "content": "call ping"}],
            "tools": tools_an,
            "tool_choice": {"type": "tool", "name": "ping"},
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "max_tokens": 32,
        },
        hdr_an,
    )
    assert code == 200
    assert sched.last_request is not None and sched.last_request.budget is None
    forced_res = json.loads(raw)
    assert forced_res["stop_reason"] == "tool_use" and forced_res["content"][0]["input"] == {"n": 42}

    sched.reset()
    sched.next_text = "plan\n</think>\n\ndone"
    code, _, _ = _post_json(
        port,
        "/v1/messages",
        {"messages": [{"role": "user", "content": "think"}], "thinking": {"type": "enabled", "budget_tokens": 2048}},
        hdr_an,
    )
    assert code == 200 and sched.last_request is not None and sched.last_request.budget is not None
    assert sched.last_request.budget[0] == 2048

    # 4. P1-8: EOS-truncated 2nd tool call keeps stop_reason="tool_use"; max_tokens truncation returns "max_tokens"
    sched.reset()
    sched.next_text = (
        "p\n</think>\n\n"
        "<tool_call>\n<function=ping>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=ping>\n<parameter=n>\n9"
    )
    sched.next_stop_reason = "stop"
    code, _, raw = _post_json(
        port, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "tools": tools_an, "max_tokens": 32}, hdr_an
    )
    assert code == 200 and json.loads(raw)["stop_reason"] == "tool_use"

    sched.next_stop_reason = "length"
    code, _, raw = _post_json(
        port, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "tools": tools_an, "max_tokens": 16}, hdr_an
    )
    assert code == 200 and json.loads(raw)["stop_reason"] == "max_tokens"

    # 5. P2-1: Immediate EOS on Anthropic SSE emits an empty text block (parity with non-streaming)
    sched.reset()
    sched.next_text = "<|im_end|>"
    code, _, raw = _post_json(
        port, "/v1/messages", {"messages": [{"role": "user", "content": "empty"}], "stream": True}, hdr_an
    )
    assert code == 200
    sse_empty = _parse_sse(raw)
    assert any(ev == "content_block_start" and '"text"' in d for ev, d in sse_empty)


def test_http_api_errors_server_cancel_security_error_and_disconnect(live_http_server) -> None:
    """Verify 429 pre-header, opaque SSE error, 503 queue timeout & server cancel (CAL-001), SecurityError 500, disconnect."""
    port, sched, ctx = live_http_server
    hdr_an = {"x-api-key": "sk-secret-key", "Content-Type": "application/json"}

    # 1. Pre-header 429 QueueFullError on stream=True (Retry-After: 5!)
    sched.reset()
    sched.next_submit_error = QueueFullError("Queue full")
    code, hdrs, _ = _post_json(
        port, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": True}, hdr_an
    )
    assert code == 429 and hdrs.get("retry-after") == "5"

    # 2. Post-headers SSE `event: error` (opaque internal 500 message, never leaks stacktrace!)
    sched.reset()
    sched.next_text = "abc\n</think>\n\ndef"
    sched.token_delay_s = 0.03
    sched.next_stream_error = RuntimeError("internal-secret-path-/tmp/foo")
    code, _, raw = _post_json(
        port, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": True}, hdr_an
    )
    sched.reset()
    assert code == 200
    sse_err = [json.loads(d) for ev, d in _parse_sse(raw) if ev == "error"]
    assert len(sse_err) == 1 and sse_err[0]["error"]["type"] == "api_error"
    assert "internal-secret-path" not in sse_err[0]["error"]["message"]

    # 3. QueueTimeoutError -> 503 JSON
    sched.reset()
    sched.next_text = ""
    sched.next_stream_error = QueueTimeoutError("timed out")
    code, _, _ = _post_json(
        port, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}, hdr_an
    )
    assert code == 503

    # 4. CAL-001: Server-initiated stop_reason="cancelled" (req.error=None) returns 503, NEVER 200 OK!
    sched.reset()
    sched.next_text = "partial"
    sched.next_stop_reason = "cancelled"
    code, _, raw = _post_json(
        port, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}, hdr_an
    )
    assert code == 503 and json.loads(raw)["error"]["type"] == "overloaded_error"

    # 5. TST-002: Jinja2 SecurityError in template -> HTTP 500 (never 400!)
    orig_renderer = ctx.renderer
    ctx.renderer = ChatTemplateRenderer("{{ ().__class__.__mro__ }}")
    try:
        code, _, raw = _post_json(
            port, "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}, hdr_an
        )
        assert code == 500 and json.loads(raw)["error"]["type"] == "api_error"
    finally:
        ctx.renderer = orig_renderer

    # 6. Client disconnect mid-SSE triggers req.cancel() cleanly
    sched.reset()
    sched.next_text = "a\n</think>\n\n" + ("token " * 30)
    sched.token_delay_s = 0.02
    req_bytes = json.dumps({"messages": [{"role": "user", "content": "stream"}], "max_tokens": 64, "stream": True}).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
        s.sendall(
            b"POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer sk-secret-key\r\n"
            + f"Content-Length: {len(req_bytes)}\r\n\r\n".encode()
            + req_bytes
        )
        _ = s.recv(256)
    assert sched.cancelled_event.wait(timeout=5.0)
    sched.reset()
