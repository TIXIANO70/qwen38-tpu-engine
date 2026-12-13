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

    def free_gb(self) -> float:
        return float("inf")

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


def _raw_http_exchange(port: int, payload: bytes) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
        s.sendall(payload)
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


def test_http_api_auth_chunked_smuggling_limits_and_health(live_http_server) -> None:
    """Verify public /health (no Infinity), auth (Bearer/x-api-key/non-ASCII), chunked, CWE-444, 413, 405."""
    port, _sched, _ctx = live_http_server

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

    # 3. Unsupported method -> JSON 405
    code, _, body = _raw_http_exchange(port, b"PUT /v1/models HTTP/1.0\r\n\r\n")
    assert code == 405 and "error" in json.loads(body)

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
    raw_req = (
        b"POST /v1/messages/count_tokens HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"x-api-key: sk-secret-key\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
        + chunked
    )
    code, _, body = _raw_http_exchange(port, raw_req)
    assert code == 200
    tok_count_dirty = json.loads(body)["input_tokens"]
    assert tok_count_dirty > 0

    # Compare count_tokens against already-clean prompt -> identical count (noise stripped!)
    clean_json = json.dumps({"system": "Clean system", "messages": [{"role": "user", "content": "Hello"}]}).encode()
    code, _, body_clean = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.0\r\nx-api-key: sk-secret-key\r\n"
        + f"Content-Length: {len(clean_json)}\r\n\r\n".encode()
        + clean_json,
    )
    assert code == 200 and json.loads(body_clean)["input_tokens"] == tok_count_dirty

    # 5. CWE-444 smuggling, malformed chunk, oversized Content-Length & oversized chunked (413), NaN/bool (400)
    # Both TE + CL -> 400
    code, _, _ = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\n"
        b"Transfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n{}",
    )
    assert code == 400
    # Unsupported TE -> 400
    code, _, _ = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\n"
        b"Transfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n",
    )
    assert code == 400
    # Malformed chunk size -> 400
    code, _, _ = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\n"
        b"Transfer-Encoding: chunked\r\n\r\nZZZZ\r\n",
    )
    assert code == 400
    # Content-Length > max_body_bytes (4096) -> 413
    code, _, _ = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.0\r\nx-api-key: sk-secret-key\r\nContent-Length: 99999\r\n\r\n",
    )
    assert code == 413
    # Chunked > max_body_bytes (4096) -> 413
    code, _, _ = _raw_http_exchange(
        port,
        b"POST /v1/messages/count_tokens HTTP/1.1\r\nx-api-key: sk-secret-key\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n2000\r\n" + (b"a" * 16),
    )
    assert code == 413
    # NaN / bool / max_tokens=0 -> 400
    for bad_body in (
        b'{"messages":[{"role":"user","content":"hi"}],"temperature":NaN}',
        b'{"messages":[{"role":"user","content":"hi"}],"temperature":true}',
        b'{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}',
    ):
        code, _, _ = _raw_http_exchange(
            port,
            b"POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer sk-secret-key\r\n"
            + f"Content-Length: {len(bad_body)}\r\n\r\n".encode()
            + bad_body,
        )
        assert code == 400


def test_http_api_openai_and_anthropic_streaming_caching_errors_and_disconnect(live_http_server) -> None:
    """Verify OpenAI/Anthropic JSON+SSE, cached_tokens/no-double-count, pings, 429 pre-headers, SSE error & cancel."""
    port, sched, _ctx = live_http_server
    hdr_oa = {"Authorization": "Bearer sk-secret-key", "Content-Type": "application/json"}
    hdr_an = {"x-api-key": "sk-secret-key", "Content-Type": "application/json"}

    def _post(path: str, obj: dict[str, Any], hdrs: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            conn.request("POST", path, body=json.dumps(obj).encode("utf-8"), headers=hdrs)
            resp = conn.getresponse()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
        finally:
            conn.close()

    # 1. OpenAI chat JSON: null temperature -> default 1.0, 0.0 -> 0.0, top_k=0 -> 0, cached_tokens
    sched.next_text = "plan</think>Answer!<|im_end|>"
    sched.next_reused = 5
    code, _, raw = _post(
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "max_completion_tokens": 32,
            "temperature": None,
            "top_k": 0,
        },
        hdr_oa,
    )
    assert code == 200
    oa_res = json.loads(raw)
    assert sched.last_request is not None
    assert sched.last_request.temperature == 1.0 and sched.last_request.top_k == 0
    assert oa_res["choices"][0]["message"]["reasoning_content"] == "plan"
    assert oa_res["choices"][0]["message"]["content"] == "Answer!"
    assert oa_res["usage"]["prompt_tokens_details"]["cached_tokens"] == 5
    assert oa_res["usage"]["total_tokens"] == oa_res["usage"]["prompt_tokens"] + oa_res["usage"]["completion_tokens"]

    # 2. OpenAI chat SSE with stream_options.include_usage=True & temperature=0.0
    sched.next_text = "think</think>Hello!"
    code, hdrs, raw = _post(
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        hdr_oa,
    )
    assert code == 200 and hdrs["content-type"].startswith("text/event-stream")
    assert sched.last_request.temperature == 0.0
    sse_oa = _parse_sse(raw)
    assert sse_oa[-1] == (None, "[DONE]")
    usage_chunk = json.loads(sse_oa[-2][1])
    assert usage_chunk["choices"] == [] and usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"] == 5

    # 3. OpenAI /v1/completions streaming
    sched.next_text = "world"
    code, _, raw = _post("/v1/completions", {"prompt": "hello ", "max_tokens": 8, "stream": True}, hdr_oa)
    assert code == 200 and b"data: [DONE]" in raw

    # 4. Anthropic /v1/messages?beta=true SSE:
    #    - lazy message_start with input_tokens = uncached (NO double counting!)
    #    - : keep-alive before message_start (prefill_delay > keepalive_s=0.08)
    #    - thinking_delta + signature_delta before content_block_stop
    #    - parallel tool_use blocks
    sched.prefill_delay_s = 0.12
    sched.next_reused = 4
    sched.next_text = (
        "step1</think>"
        "<tool_call>\n<function=ping>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=ping>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"
    )
    tools_an = [{"name": "ping", "input_schema": {"type": "object", "properties": {"n": {"type": "integer"}}}}]
    code, _, raw = _post(
        "/v1/messages?beta=true",
        {"messages": [{"role": "user", "content": "ping twice"}], "tools": tools_an, "max_tokens": 64, "stream": True},
        hdr_an,
    )
    sched.prefill_delay_s = 0.0
    assert code == 200
    sse_an = _parse_sse(raw)
    assert any(ev == "comment" for ev, _ in sse_an)  # keep-alive fired during prefill wait!
    msg_starts = [json.loads(d) for ev, d in sse_an if ev == "message_start"]
    assert len(msg_starts) == 1
    u_start = msg_starts[0]["message"]["usage"]
    assert u_start["cache_read_input_tokens"] == 4
    assert u_start["input_tokens"] == len(sched.last_request.prompt) - 4
    # signature_delta emitted before thinking block closes
    sig_deltas = [json.loads(d) for ev, d in sse_an if ev == "content_block_delta" and '"signature_delta"' in d]
    assert len(sig_deltas) == 1
    tool_starts = [json.loads(d) for ev, d in sse_an if ev == "content_block_start" and '"tool_use"' in d]
    assert len(tool_starts) == 2
    msg_deltas = [json.loads(d) for ev, d in sse_an if ev == "message_delta"]
    assert msg_deltas[-1]["delta"]["stop_reason"] == "tool_use"

    # 4b. disable_parallel_tool_use=True stops cleanly after 1st tool_use
    sched.next_text = (
        "step1</think>"
        "<tool_call>\n<function=ping>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=ping>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"
    )
    code, _, raw = _post(
        "/v1/messages",
        {
            "messages": [{"role": "user", "content": "ping once"}],
            "tools": tools_an,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "max_tokens": 64,
            "stream": False,
        },
        hdr_an,
    )
    assert code == 200
    an_single = json.loads(raw)
    assert an_single["stop_reason"] == "tool_use"
    assert len([b for b in an_single["content"] if b["type"] == "tool_use"]) == 1

    # 4c. max_tokens truncation mid-<tool_call> flushes partial XML as text (stop_reason="max_tokens")
    sched.next_text = "plan</think><tool_call>\n<function=ping>\n<parameter=n>\n9"
    sched.next_stop_reason = "length"
    code, _, raw = _post(
        "/v1/messages",
        {"messages": [{"role": "user", "content": "cut off"}], "tools": tools_an, "max_tokens": 16, "stream": False},
        hdr_an,
    )
    sched.next_stop_reason = "stop"
    assert code == 200
    an_trunc = json.loads(raw)
    assert an_trunc["stop_reason"] == "max_tokens"
    assert any(b["type"] == "text" and "<tool_call>" in b["text"] for b in an_trunc["content"])

    # 5. Pre-header 429 QueueFullError on stream=True (Retry-After: 5!)
    sched.next_submit_error = QueueFullError("Queue full")
    code, hdrs, raw = _post(
        "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": True}, hdr_an
    )
    assert code == 429 and hdrs.get("retry-after") == "5"

    # 6. Post-headers SSE `event: error` (opaque internal 500 message, never leaks stacktrace!)
    sched.next_text = "abc</think>def"
    sched.token_delay_s = 0.03
    sched.next_stream_error = RuntimeError("internal-secret-path-/tmp/foo")
    code, _, raw = _post(
        "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": True}, hdr_an
    )
    sched.token_delay_s = 0.0
    assert code == 200
    sse_err = [json.loads(d) for ev, d in _parse_sse(raw) if ev == "error"]
    assert len(sse_err) == 1
    assert sse_err[0]["error"]["type"] == "api_error"
    assert "internal-secret-path" not in sse_err[0]["error"]["message"]

    # 7. QueueTimeoutError -> 503 JSON on non-streaming
    sched.next_text = ""
    sched.next_stream_error = QueueTimeoutError("timed out")
    code, _, _ = _post(
        "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": False}, hdr_an
    )
    assert code == 503

    # 8. Client disconnect mid-SSE triggers req.cancel() cleanly
    sched.next_text = "a</think>" + ("token " * 30)
    sched.token_delay_s = 0.02
    sched.cancelled_event.clear()
    req_bytes = json.dumps({"messages": [{"role": "user", "content": "stream"}], "max_tokens": 64, "stream": True}).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as s:
        s.sendall(
            b"POST /v1/chat/completions HTTP/1.0\r\nAuthorization: Bearer sk-secret-key\r\n"
            + f"Content-Length: {len(req_bytes)}\r\n\r\n".encode()
            + req_bytes
        )
        _ = s.recv(256)
    # Socket closed abruptly -> handler must cancel Request!
    assert sched.cancelled_event.wait(timeout=5.0)
    sched.token_delay_s = 0.0
