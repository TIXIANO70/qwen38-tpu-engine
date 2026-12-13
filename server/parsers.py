"""Sandboxed Qwen3.8 chat-template renderer, incremental TokenStream, StopFilter, and O(N) qwen3_coder XML parser.

Pure-runtime module (zero PyTorch, zero transformers) designed for Kaggle TPU v5e-8:
- Uses `jinja2.sandbox.ImmutableSandboxedEnvironment` with a no-op `_GenerationExtension`
  supporting `{%- generation %}...{%- endgeneration %}` from `Qwen/Qwen3.8-27B/chat_template.jinja`,
  exact HuggingFace `_tojson` semantics, `raise_exception`, and `strftime_now`.
- Resolves `(enable_thinking: bool, reasoning_effort: str)` strictly in Python onto Qwen3.8's
  domain `("xhigh", "medium", "low")` — never passes `None` into Jinja templates.
- Preserves canonical ByteLevel BPE merges (e.g. `\n\n`) on forced `tool_choice` prefixes by
  splitting at the last `<|im_start|>assistant` boundary without re-tokenizing long histories.
- Decodes incrementally with `skip_special_tokens=False`, explicit EOS `stop_ids` filtering,
  and a CJK-safe bounded UTF-8 buffer (max 4 consecutive stalled tokens, immune to literal U+FFFD).
- Parses parallel `qwen3_coder` XML `<tool_call>` blocks via a strictly O(N) cursor scanner
  (ReDoS-free, handles embedded `</parameter>` and `</function>` inside code, preserves Python
  indentation by trimming at most 1 leading and 1 trailing `\n`, and applies union-safe JSON coercion).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

import jinja2
import jinja2.exceptions
import jinja2.ext
import jinja2.nodes
import jinja2.parser
import jinja2.sandbox

from engine.scheduler import strip_prompt_noise

VALID_REASONING_EFFORTS: tuple[str, ...] = ("xhigh", "medium", "low")
DEFAULT_REASONING_EFFORT: str = "xhigh"
MAX_STOP_SEQUENCES: int = 16
MAX_STOP_SEQUENCE_LEN: int = 256
MAX_UTF8_BUFFER_TOKENS: int = 4

# Text-only v1 (Spec §1.3): reject multimodal content blocks cleanly with HTTP 400.
_MULTIMODAL_BLOCK_TYPES: frozenset[str] = frozenset(
    {"image", "image_url", "video", "video_url", "input_image", "input_audio", "audio", "document"}
)


def _reject_non_finite_constant(token: str) -> NoReturn:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly rejecting NaN / Infinity / -Infinity constants."""
    return json.loads(raw, parse_constant=_reject_non_finite_constant)


def _tojson(
    v: Any,
    ensure_ascii: bool = False,
    indent: int | None = None,
    separators: tuple[str, str] | None = None,
    sort_keys: bool = False,
) -> str:
    """HuggingFace-compatible `tojson` Jinja filter (no HTML escaping, supports `indent` & `separators`)."""
    return json.dumps(
        v,
        ensure_ascii=ensure_ascii,
        indent=indent,
        separators=separators,
        sort_keys=sort_keys,
        allow_nan=False,
    )


class _GenerationExtension(jinja2.ext.Extension):
    """No-op Jinja2 extension supporting `{%- generation %}...{%- endgeneration %}` blocks in Qwen3.8 templates."""

    tags = {"generation"}

    def parse(self, parser: jinja2.parser.Parser) -> jinja2.nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.CallBlock(
            self.call_method("_render_generation", []),
            [],
            [],
            body,
        ).set_lineno(lineno)

    def _render_generation(self, caller: Callable[[], str]) -> str:
        return caller()


def _raise_exception(message: str) -> NoReturn:
    raise jinja2.exceptions.TemplateError(str(message))


def _strftime_now(fmt: str) -> str:
    return datetime.now().strftime(str(fmt))


# ---------------------------------------------------------------------------
# Pure Tokenizer Adapter (wraps HF `tokenizers.Tokenizer` or synthetic test tokenizers)
# ---------------------------------------------------------------------------


class TokenizerAdapter:
    """Uniform pure-runtime wrapper over `tokenizers.Tokenizer` (or lightweight test tokenizers)."""

    def __init__(self, tokenizer: Any) -> None:
        self._tok = tokenizer

    @classmethod
    def from_file(cls, path: str | Path) -> TokenizerAdapter:
        from tokenizers import Tokenizer

        tok_path = Path(path)
        if tok_path.is_dir():
            tok_path = tok_path / "tokenizer.json"
        return cls(Tokenizer.from_file(str(tok_path)))

    def encode_ids(self, text: str) -> list[int]:
        if hasattr(self._tok, "encode_ids"):
            return [int(t) for t in self._tok.encode_ids(text)]
        enc = self._tok.encode(text, add_special_tokens=False)
        ids = enc.ids if hasattr(enc, "ids") else enc
        return [int(t) for t in ids]

    def decode_ids(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        int_ids = [int(t) for t in ids]
        if hasattr(self._tok, "decode_ids"):
            return str(self._tok.decode_ids(int_ids, skip_special_tokens=skip_special_tokens))
        return str(self._tok.decode(int_ids, skip_special_tokens=skip_special_tokens))

    def token_to_id(self, token: str) -> int | None:
        if hasattr(self._tok, "token_to_id"):
            val = self._tok.token_to_id(token)
            return None if val is None else int(val)
        return None


def load_chat_template_source(model_dir_or_template: str | Path) -> str:
    """Load Jinja chat template from `chat_template.jinja`, falling back to `tokenizer_config.json`."""
    if isinstance(model_dir_or_template, str) and (
        "{%" in model_dir_or_template or "{{" in model_dir_or_template
    ):
        return model_dir_or_template

    p = Path(model_dir_or_template)
    if p.is_file():
        if p.name == "tokenizer_config.json":
            return _extract_template_from_tokenizer_config(p)
        return p.read_text(encoding="utf-8")

    jinja_file = p / "chat_template.jinja"
    if jinja_file.is_file():
        return jinja_file.read_text(encoding="utf-8")

    tc_file = p / "tokenizer_config.json"
    if tc_file.is_file():
        return _extract_template_from_tokenizer_config(tc_file)

    raise FileNotFoundError(
        f"Neither chat_template.jinja nor tokenizer_config.json with chat_template found in {p}"
    )


def _extract_template_from_tokenizer_config(tc_path: Path) -> str:
    data = json.loads(tc_path.read_text(encoding="utf-8"))
    tmpl = data.get("chat_template")
    if isinstance(tmpl, str) and tmpl:
        return tmpl
    if isinstance(tmpl, list):
        for entry in tmpl:
            if isinstance(entry, dict) and entry.get("name") == "default" and isinstance(entry.get("template"), str):
                return entry["template"]
        for entry in tmpl:
            if isinstance(entry, dict) and isinstance(entry.get("template"), str):
                return entry["template"]
    raise ValueError(f"No valid 'chat_template' string found in {tc_path}")


class ChatTemplateRenderer:
    """Sandboxed Jinja2 chat-template renderer matching HuggingFace `Qwen/Qwen3.8-27B`."""

    def __init__(
        self,
        template_source: str,
        *,
        bos_token: str = "",
        eos_token: str = "<|im_end|>",
        reasoning_effort_default: str = DEFAULT_REASONING_EFFORT,
    ) -> None:
        if reasoning_effort_default not in VALID_REASONING_EFFORTS:
            raise ValueError(
                f"reasoning_effort_default must be one of {VALID_REASONING_EFFORTS}, got {reasoning_effort_default!r}"
            )
        self.template_source = str(template_source)
        self.bos_token = str(bos_token)
        self.eos_token = str(eos_token)
        self.reasoning_effort_default = reasoning_effort_default

        self.env = jinja2.sandbox.ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols", _GenerationExtension],
        )
        self.env.filters["tojson"] = _tojson
        self.env.globals["raise_exception"] = _raise_exception
        self.env.globals["strftime_now"] = _strftime_now
        self._template = self.env.from_string(self.template_source)

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        reasoning_effort_default: str = DEFAULT_REASONING_EFFORT,
    ) -> ChatTemplateRenderer:
        src = load_chat_template_source(model_dir)
        bos_token = ""
        eos_token = "<|im_end|>"
        tc_path = Path(model_dir) / "tokenizer_config.json"
        if tc_path.is_file():
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
            if isinstance(tc.get("bos_token"), str):
                bos_token = tc["bos_token"]
            if isinstance(tc.get("eos_token"), str):
                eos_token = tc["eos_token"]
        return cls(
            src,
            bos_token=bos_token,
            eos_token=eos_token,
            reasoning_effort_default=reasoning_effort_default,
        )

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        reasoning_effort: str | None = None,
    ) -> str:
        """Render chat messages into prompt text. Never passes `None` for thinking/effort kwargs."""
        effort = self.reasoning_effort_default if reasoning_effort is None else str(reasoning_effort)
        if effort not in VALID_REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {VALID_REASONING_EFFORTS}, got {effort!r}")
        kwargs: dict[str, Any] = {
            "messages": list(messages),
            "tools": list(tools) if tools else None,
            "add_generation_prompt": bool(add_generation_prompt),
            "enable_thinking": bool(enable_thinking),
            "reasoning_effort": effort,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
        }
        try:
            return self._template.render(**kwargs)
        except jinja2.exceptions.SecurityError:
            raise
        except jinja2.exceptions.TemplateError as e:
            raise ValueError(f"Chat template rendering failed: {e}") from e


def detect_initial_mode(rendered_prompt: str) -> str:
    """Detect whether the rendered assistant prompt begins inside `<think>` (`'thinking'`) or `'text'`.

    Inspects only the trailing assistant turn after the last `<|im_start|>assistant` because
    `enable_thinking=False` renders `<think>\n\n</think>\n\n` (which contains both tags).
    """
    marker = "<|im_start|>assistant"
    cut = rendered_prompt.rfind(marker)
    tail = rendered_prompt[cut:] if cut >= 0 else rendered_prompt
    return "thinking" if tail.rfind("<think>") > tail.rfind("</think>") else "text"


# ---------------------------------------------------------------------------
# Thinking / Tool-Choice / Stop-Sequence Request Control Parsers
# ---------------------------------------------------------------------------


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    return int(val)


def resolve_thinking_controls(
    req: Mapping[str, Any],
    *,
    default_effort: str = DEFAULT_REASONING_EFFORT,
    default_budget: int | None = None,
) -> tuple[bool, str, int | None]:
    """Resolve `(enable_thinking, reasoning_effort, think_budget)` cleanly onto Qwen3.8's valid domain."""
    ctk = req.get("chat_template_kwargs")
    if ctk is None:
        ctk = {}
    elif not isinstance(ctk, Mapping):
        raise ValueError("chat_template_kwargs must be an object")

    th = req.get("thinking")
    if th is None:
        th = {}
    elif not isinstance(th, Mapping):
        raise ValueError("thinking must be an object")

    reasoning = req.get("reasoning")
    if reasoning is None:
        reasoning = {}
    elif not isinstance(reasoning, Mapping):
        raise ValueError("reasoning must be an object")

    th_type = th.get("type")
    if th_type is not None and th_type not in ("enabled", "disabled", "adaptive"):
        raise ValueError(f"Unsupported thinking.type: {th_type!r}")

    enable_thinking = True
    if "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
        if not isinstance(ctk["enable_thinking"], bool):
            raise ValueError("chat_template_kwargs.enable_thinking must be a boolean")
        enable_thinking = ctk["enable_thinking"]
    elif th_type == "disabled":
        enable_thinking = False

    raw_effort = ctk.get("reasoning_effort")
    if raw_effort is None:
        raw_effort = req.get("reasoning_effort")
    if raw_effort is None:
        raw_effort = reasoning.get("effort")

    effort = default_effort
    if raw_effort is not None:
        if not isinstance(raw_effort, str):
            raise ValueError("reasoning_effort must be a string")
        key = raw_effort.strip().lower()
        if key in ("xhigh", "high"):
            effort = "xhigh"
        elif key == "medium":
            effort = "medium"
        elif key in ("low", "minimal"):
            effort = "low"
        elif key == "none":
            enable_thinking = False
            effort = default_effort
        else:
            raise ValueError(
                f"Unsupported reasoning_effort {raw_effort!r}; expected one of 'xhigh', 'high', 'medium', 'low', 'none'"
            )
    elif th_type == "enabled":
        raw_bt = th.get("budget_tokens")
        if raw_bt is not None:
            bt = _as_strict_int(raw_bt, "thinking.budget_tokens")
            if bt < 0:
                raise ValueError(f"thinking.budget_tokens must be >= 0, got {bt}")
            effort = "xhigh" if bt >= 8192 else ("medium" if bt >= 2048 else "low")

    think_budget: int | None = None
    if enable_thinking:
        raw_b: Any = None
        if th_type == "enabled" and th.get("budget_tokens") is not None:
            raw_b = th.get("budget_tokens")
            b_name = "thinking.budget_tokens"
        elif req.get("thinking_budget") is not None:
            raw_b = req.get("thinking_budget")
            b_name = "thinking_budget"
        elif reasoning.get("max_tokens") is not None:
            raw_b = reasoning.get("max_tokens")
            b_name = "reasoning.max_tokens"
        else:
            raw_b = default_budget
            b_name = "default_budget"
        if raw_b is not None:
            b_int = _as_strict_int(raw_b, b_name)
            if b_int < 0:
                raise ValueError(f"{b_name} must be >= 0, got {b_int}")
            think_budget = b_int if b_int > 0 else None

    return enable_thinking, effort, think_budget


def _declared_tool_names(tools: Sequence[Mapping[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    for t in tools or ():
        fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
        name = fn.get("name") if isinstance(fn, Mapping) else None
        if isinstance(name, str) and name:
            names.add(name)
    return names


def tool_choice_of(
    req: Mapping[str, Any],
    api: str,
    tools: Sequence[Mapping[str, Any]] | None,
) -> tuple[str | None, bool]:
    """Parse `(choice, disable_parallel)` and validate named choices against declared `tools`."""
    tc = req.get("tool_choice")
    disable_parallel = False
    if api == "openai" and req.get("parallel_tool_calls") is False:
        disable_parallel = True

    if tc is None:
        return None, disable_parallel

    declared = _declared_tool_names(tools)
    choice: str | None = None

    if api == "anthropic":
        if not isinstance(tc, Mapping):
            raise ValueError("Anthropic tool_choice must be an object")
        if tc.get("disable_parallel_tool_use") is True:
            disable_parallel = True
        kind = tc.get("type", "auto")
        if kind == "auto":
            choice = None
        elif kind == "none":
            choice = "none"
        elif kind == "any":
            choice = "any"
        elif kind == "tool":
            name = tc.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("Anthropic tool_choice type='tool' requires a non-empty 'name'")
            choice = name
        else:
            raise ValueError(f"Unsupported Anthropic tool_choice.type: {kind!r}")
    else:
        if isinstance(tc, str):
            if tc == "auto":
                choice = None
            elif tc == "none":
                choice = "none"
            elif tc == "required":
                choice = "any"
            else:
                raise ValueError(f"Unsupported OpenAI tool_choice: {tc!r}")
        elif isinstance(tc, Mapping):
            fn = tc.get("function")
            if tc.get("type") == "function" and isinstance(fn, Mapping) and isinstance(fn.get("name"), str) and fn["name"]:
                choice = fn["name"]
            else:
                raise ValueError("OpenAI object tool_choice must specify type='function' and function.name")
        else:
            raise ValueError("OpenAI tool_choice must be a string or object")

    if choice == "any" and not declared:
        raise ValueError("tool_choice forces a tool call but no tools were provided")
    if choice not in (None, "none", "any") and choice not in declared:
        raise ValueError(f"Requested tool_choice {choice!r} is not declared in tools")

    return choice, disable_parallel


def build_forced_tool_suffix(choice: str | None, initial_mode: str) -> tuple[str, str]:
    """Return `(prompt_suffix, post_tool_call_seed)` in exact Qwen3.8 `qwen3_coder` XML format."""
    if choice in (None, "none"):
        return "", ""
    post_seed = "\n<function=" if choice == "any" else f"\n<function={choice}>\n"
    if initial_mode == "thinking":
        # `rendered` ends with `<think>\n`; adding `\n</think>\n\n<tool_call>...` merges into
        # canonical ByteLevel BPE `<think>\n\n</think>\n\n<tool_call>...` matching chat_template.jinja!
        return f"\n</think>\n\n<tool_call>{post_seed}", post_seed
    return f"<tool_call>{post_seed}", post_seed


def encode_prompt_with_suffix(
    tokenizer: TokenizerAdapter,
    rendered_prompt: str,
    forced_suffix: str = "",
) -> tuple[list[int], list[int]]:
    """Encode `(base_ids, full_ids)` preserving canonical BPE merges across `forced_suffix`.

    Splits at the last `<|im_start|>assistant` boundary so long conversation histories are
    tokenized only once while the assistant suffix gets exact BPE `\n\n` merging.
    """
    if not forced_suffix:
        ids = tokenizer.encode_ids(rendered_prompt)
        return ids, ids
    marker = "<|im_start|>assistant"
    cut = rendered_prompt.rfind(marker)
    if cut <= 0:
        return tokenizer.encode_ids(rendered_prompt), tokenizer.encode_ids(rendered_prompt + forced_suffix)
    head_ids = tokenizer.encode_ids(rendered_prompt[:cut])
    tail = rendered_prompt[cut:]
    base_ids = head_ids + tokenizer.encode_ids(tail)
    full_ids = head_ids + tokenizer.encode_ids(tail + forced_suffix)
    return base_ids, full_ids


def stops_of(req: Mapping[str, Any], *, key: str | None = None) -> list[str]:
    """Extract and validate stop sequences (`len <= 16`, each `len <= 256`, strictly strings)."""
    raw = req.get(key) if key is not None else req.get("stop_sequences", req.get("stop"))
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, list):
        items = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError(f"Stop sequences must be strings, got {type(item).__name__}")
            items.append(item)
    else:
        raise ValueError("stop / stop_sequences must be a string or list of strings")

    stops = [s for s in items if s]
    if len(stops) > MAX_STOP_SEQUENCES:
        raise ValueError(f"At most {MAX_STOP_SEQUENCES} stop sequences supported, got {len(stops)}")
    for s in stops:
        if len(s) > MAX_STOP_SEQUENCE_LEN:
            raise ValueError(f"Stop sequence length {len(s)} exceeds maximum {MAX_STOP_SEQUENCE_LEN}")
    return stops


# ---------------------------------------------------------------------------
# OpenAI & Anthropic Message Normalization (Text-Only v1)
# ---------------------------------------------------------------------------


def _reject_multimodal_block(block: Mapping[str, Any]) -> None:
    btype = block.get("type")
    if isinstance(btype, str) and btype in _MULTIMODAL_BLOCK_TYPES:
        raise ValueError(f"Multimodal content block {btype!r} is not supported (text-only v1)")


def _merge_leading_system_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive leading system messages with `\\n\\n` (Qwen3.8 requires a single leading system)."""
    if len(msgs) < 2 or msgs[0].get("role") != "system":
        return msgs
    sys_parts: list[str] = []
    idx = 0
    while idx < len(msgs) and msgs[idx].get("role") == "system":
        text = str(msgs[idx].get("content", ""))
        if text:
            sys_parts.append(text)
        idx += 1
    merged = {"role": "system", "content": "\n\n".join(sys_parts)}
    return [merged] + msgs[idx:]


def _extract_anthropic_tool_result_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return strip_prompt_noise(content)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, Mapping):
                raise ValueError("tool_result content items must be objects")
            _reject_multimodal_block(item)
            if item.get("type") == "text":
                text = item.get("text", "")
                if not isinstance(text, str):
                    raise ValueError("text block 'text' must be a string")
                parts.append(strip_prompt_noise(text))
        return "\n".join(parts)
    raise ValueError("tool_result content must be a string or list of content blocks")


def _convert_anthropic_user(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"role": "user", "content": strip_prompt_noise(content)}]
    if not isinstance(content, list):
        raise ValueError("Anthropic message content must be a string or list of blocks")
    texts: list[str] = []
    results: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, Mapping):
            raise ValueError("Anthropic content blocks must be objects")
        _reject_multimodal_block(block)
        btype = block.get("type")
        if btype == "text":
            raw_t = block.get("text", "")
            if not isinstance(raw_t, str):
                raise ValueError("Anthropic text block 'text' must be a string")
            cleaned = strip_prompt_noise(raw_t)
            if cleaned.strip():
                texts.append(cleaned)
        elif btype == "tool_result":
            results.append(
                {
                    "role": "tool",
                    "content": _extract_anthropic_tool_result_text(block.get("content", "")),
                    "tool_call_id": str(block.get("tool_use_id", "")),
                }
            )
    out = list(results)
    if texts:
        out.append({"role": "user", "content": "\n".join(texts)})
    elif not results:
        # Preserve standalone user turn even if noise-stripping emptied it.
        out.append({"role": "user", "content": ""})
    return out


def _convert_anthropic_assistant(content: Any) -> dict[str, Any]:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    if not isinstance(content, list):
        raise ValueError("Anthropic assistant content must be a string or list of blocks")
    texts: list[str] = []
    thinks: list[str] = []
    calls: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, Mapping):
            raise ValueError("Anthropic content blocks must be objects")
        _reject_multimodal_block(block)
        btype = block.get("type")
        if btype == "text":
            texts.append(str(block.get("text", "")))
        elif btype == "thinking":
            thinks.append(str(block.get("thinking", "")))
        elif btype == "redacted_thinking":
            continue
        elif btype == "tool_use":
            name = block.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("Anthropic tool_use block requires non-empty 'name'")
            inp = block.get("input", {})
            if not isinstance(inp, Mapping):
                inp = {"_raw": inp}
            calls.append(
                {
                    "id": str(block.get("id", "")),
                    "type": "function",
                    "function": {"name": name, "arguments": dict(inp)},
                }
            )
    msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts)}
    if thinks:
        msg["reasoning_content"] = "\n".join(thinks)
    if calls:
        msg["tool_calls"] = calls
    return msg


def anthropic_to_messages(req: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert an Anthropic `/v1/messages` request into `(messages, openai_tools)` for `ChatTemplateRenderer`."""
    raw_msgs = req.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("'messages' must be a non-empty list")

    msgs: list[dict[str, Any]] = []
    sysm = req.get("system")
    if sysm is not None:
        if isinstance(sysm, str):
            sys_text = strip_prompt_noise(sysm)
        elif isinstance(sysm, list):
            parts: list[str] = []
            for blk in sysm:
                if not isinstance(blk, Mapping):
                    raise ValueError("Anthropic system blocks must be objects")
                _reject_multimodal_block(blk)
                if blk.get("type") == "text":
                    parts.append(strip_prompt_noise(str(blk.get("text", ""))))
            sys_text = "\n".join(p for p in parts if p)
        else:
            raise ValueError("Anthropic 'system' must be a string or list of text blocks")
        if sys_text.strip():
            msgs.append({"role": "system", "content": sys_text})

    for m in raw_msgs:
        if not isinstance(m, Mapping):
            raise ValueError("Each message must be an object")
        role = m.get("role")
        content = m.get("content", "")
        if role == "user":
            msgs.extend(_convert_anthropic_user(content))
        elif role == "assistant":
            msgs.append(_convert_anthropic_assistant(content))
        elif role == "system":
            if isinstance(content, str):
                cleaned = strip_prompt_noise(content)
            elif isinstance(content, list):
                s_parts = []
                for blk in content:
                    if isinstance(blk, Mapping):
                        _reject_multimodal_block(blk)
                        if blk.get("type") == "text":
                            s_parts.append(strip_prompt_noise(str(blk.get("text", ""))))
                cleaned = "\n".join(s_parts)
            else:
                raise ValueError("System message content must be string or list")
            if cleaned.strip():
                msgs.append({"role": "system", "content": cleaned})
        else:
            raise ValueError(f"Unsupported Anthropic message role: {role!r}")

    msgs = _merge_leading_system_messages(msgs)

    raw_tools = req.get("tools") or []
    if not isinstance(raw_tools, list):
        raise ValueError("'tools' must be a list")
    tools: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, Mapping) or not isinstance(t.get("name"), str) or not t["name"]:
            continue
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": str(t.get("description", "")),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    return msgs, tools


def _parse_openai_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if raw_args is None:
        return {}
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return {}
        try:
            parsed = strict_json_loads(raw_args)
        except ValueError:
            return {"_raw": raw_args}
        return dict(parsed) if isinstance(parsed, Mapping) else {"_raw": parsed}
    return {"_raw": raw_args}


def openai_to_messages(req: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert an OpenAI `/v1/chat/completions` request into `(messages, tools)` without mutating `req`."""
    raw_msgs = req.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("'messages' must be a non-empty list")

    msgs: list[dict[str, Any]] = []
    for m in raw_msgs:
        if not isinstance(m, Mapping):
            raise ValueError("Each message must be an object")
        role = m.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"Unsupported OpenAI message role: {role!r}")

        raw_content = m.get("content")
        if raw_content is None:
            content_str = ""
        elif isinstance(raw_content, str):
            content_str = strip_prompt_noise(raw_content) if role in ("system", "user", "tool") else raw_content
        elif isinstance(raw_content, list):
            parts: list[str] = []
            for blk in raw_content:
                if not isinstance(blk, Mapping):
                    raise ValueError("Message content items must be objects")
                _reject_multimodal_block(blk)
                if blk.get("type") == "text":
                    txt = blk.get("text", "")
                    if not isinstance(txt, str):
                        raise ValueError("Content text item must be a string")
                    parts.append(strip_prompt_noise(txt) if role in ("system", "user", "tool") else txt)
            content_str = "\n".join(parts)
        else:
            raise ValueError("Message content must be a string, list, or null")

        out_m: dict[str, Any] = {"role": role, "content": content_str}
        if role == "tool" and m.get("tool_call_id") is not None:
            out_m["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name") is not None:
            out_m["name"] = str(m["name"])

        rc = m.get("reasoning_content")
        if rc is None and isinstance(m.get("reasoning"), str):
            rc = m["reasoning"]
        if isinstance(rc, str) and rc:
            out_m["reasoning_content"] = rc

        raw_tcs = m.get("tool_calls")
        if raw_tcs:
            if not isinstance(raw_tcs, list):
                raise ValueError("message.tool_calls must be a list")
            copied_tcs: list[dict[str, Any]] = []
            for tc in raw_tcs:
                if not isinstance(tc, Mapping):
                    raise ValueError("tool_call entries must be objects")
                fn = tc.get("function")
                if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str) or not fn["name"]:
                    raise ValueError("tool_call.function must have a non-empty 'name'")
                copied_tcs.append(
                    {
                        "id": str(tc.get("id", "")),
                        "type": "function",
                        "function": {
                            "name": fn["name"],
                            "arguments": _parse_openai_tool_arguments(fn.get("arguments")),
                        },
                    }
                )
            out_m["tool_calls"] = copied_tcs
        msgs.append(out_m)

    msgs = _merge_leading_system_messages(msgs)

    raw_tools = req.get("tools") or []
    if not isinstance(raw_tools, list):
        raise ValueError("'tools' must be a list")
    tools = [dict(t) for t in raw_tools if isinstance(t, Mapping)]
    return msgs, tools


# ---------------------------------------------------------------------------
# Strict O(N) `qwen3_coder` XML Tool-Call Parser & Union-Safe JSON Coercion
# ---------------------------------------------------------------------------


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return pos


def _trim_single_edge_newlines(val: str) -> str:
    """Trim at most 1 leading `\\n` and 1 trailing `\\n` (preserves Python indentation)."""
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]
    return val


def _collect_schema_types(prop_schema: Mapping[str, Any] | None) -> set[str]:
    if not isinstance(prop_schema, Mapping):
        return set()
    allowed: set[str] = set()
    t = prop_schema.get("type")
    if isinstance(t, str):
        allowed.add(t)
    elif isinstance(t, list):
        for item in t:
            if isinstance(item, str):
                allowed.add(item)
    for union_key in ("anyOf", "oneOf"):
        variants = prop_schema.get(union_key)
        if isinstance(variants, list):
            for variant in variants:
                if isinstance(variant, Mapping):
                    allowed.update(_collect_schema_types(variant))
    return allowed


def _matches_schema_type(val: Any, allowed: set[str]) -> bool:
    if val is None:
        return "null" in allowed
    # Check bool BEFORE int (in Python bool is a subclass of int).
    if isinstance(val, bool):
        return "boolean" in allowed
    if isinstance(val, int):
        return "integer" in allowed or "number" in allowed
    if isinstance(val, float):
        return "number" in allowed
    if isinstance(val, str):
        return "string" in allowed
    if isinstance(val, list):
        return "array" in allowed
    if isinstance(val, dict):
        return "object" in allowed
    return False


def _coerce_param_value(raw: str, prop_schema: Mapping[str, Any] | None) -> Any:
    """Union-safe JSON coercion matching `parameters` / `input_schema` without corrupting strings."""
    allowed = _collect_schema_types(prop_schema)
    if allowed == {"string"}:
        return raw

    stripped = raw.strip()
    if "boolean" in allowed and stripped in ("True", "False"):
        return stripped == "True"

    try:
        parsed = strict_json_loads(raw)
    except ValueError:
        return raw

    if not allowed:
        return parsed
    if _matches_schema_type(parsed, allowed):
        return parsed
    return raw


def _schema_properties_for_tool(
    name: str, tools: Sequence[Mapping[str, Any]] | None
) -> Mapping[str, Any]:
    for t in tools or ():
        fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
        if isinstance(fn, Mapping) and fn.get("name") == name:
            params = fn.get("parameters") or fn.get("input_schema") or {}
            if isinstance(params, Mapping):
                props = params.get("properties")
                if isinstance(props, Mapping):
                    return props
    return {}


def _parse_parameters_linear(func_body: str, props: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly O(N) cursor parser for `<parameter=KEY>VALUE</parameter>` inside one `<function=...>`."""
    args: dict[str, Any] = {}
    n = len(func_body)
    cur = 0
    open_tag = "<parameter="
    close_tag = "</parameter>"
    open_len = len(open_tag)
    close_len = len(close_tag)

    while cur < n:
        p_start = func_body.find(open_tag, cur)
        if p_start < 0:
            break
        gt = func_body.find(">", p_start + open_len)
        if gt < 0:
            break
        key = func_body[p_start + open_len : gt].strip()
        val_start = gt + 1

        search = val_start
        matched_close = -1
        next_cur = n
        while True:
            c_idx = func_body.find(close_tag, search)
            if c_idx < 0:
                break
            q = _skip_ws(func_body, c_idx + close_len)
            if q == n or func_body.startswith(open_tag, q):
                matched_close = c_idx
                next_cur = q
                break
            # Embedded literal `</parameter>` inside payload (e.g. Python source code): keep scanning.
            search = c_idx + close_len

        if matched_close < 0:
            # No closing `</parameter>` exists anywhere in the remaining text -> exit in O(N).
            break
        raw_val = _trim_single_edge_newlines(func_body[val_start:matched_close])
        if key:
            prop_schema = props.get(key) if isinstance(props, Mapping) else None
            args[key] = _coerce_param_value(raw_val, prop_schema if isinstance(prop_schema, Mapping) else None)
        cur = next_cur
    return args


def parse_tool_call_body(
    body: str,
    tools: Sequence[Mapping[str, Any]] | None = None,
    *,
    id_prefix: str = "call_",
) -> list[dict[str, Any]]:
    """Parse one `<tool_call>...</tool_call>` interior into `[{id, name, input}]` in strict O(N) time."""
    calls: list[dict[str, Any]] = []
    n = len(body)
    cur = 0
    fn_open = "<function="
    fn_close = "</function>"
    open_len = len(fn_open)
    close_len = len(fn_close)

    while cur < n:
        f_start = body.find(fn_open, cur)
        if f_start < 0:
            break
        gt = body.find(">", f_start + open_len)
        if gt < 0:
            break
        name = body[f_start + open_len : gt].strip()
        if not name or "\n" in name or "<" in name:
            cur = gt + 1
            continue
        inner_start = gt + 1

        search = inner_start
        matched_close = -1
        next_cur = n
        while True:
            c_idx = body.find(fn_close, search)
            if c_idx < 0:
                break
            q = _skip_ws(body, c_idx + close_len)
            if q == n or body.startswith(fn_open, q) or body.startswith("</tool_call>", q):
                matched_close = c_idx
                next_cur = q
                break
            # Embedded literal `</function>` inside code parameter: keep scanning.
            search = c_idx + close_len

        if matched_close < 0:
            break
        func_body = body[inner_start:matched_close]
        props = _schema_properties_for_tool(name, tools)
        args = _parse_parameters_linear(func_body, props)
        calls.append({"id": f"{id_prefix}{uuid.uuid4().hex[:24]}", "name": name, "input": args})
        cur = next_cur

    return calls


def parse_qwen3_coder_tool_calls(
    text: str,
    tools: Sequence[Mapping[str, Any]] | None = None,
    *,
    id_prefix: str = "call_",
) -> list[dict[str, Any]]:
    """Parse one or more parallel `<tool_call>...</tool_call>` blocks from text in strict O(N) time."""
    open_tc = "<tool_call>"
    close_tc = "</tool_call>"
    if open_tc not in text:
        return parse_tool_call_body(text, tools=tools, id_prefix=id_prefix)

    calls: list[dict[str, Any]] = []
    n = len(text)
    cur = 0
    while cur < n:
        start = text.find(open_tc, cur)
        if start < 0:
            break
        body_start = start + len(open_tc)
        end = text.find(close_tc, body_start)
        if end < 0:
            break
        calls.extend(parse_tool_call_body(text[body_start:end], tools=tools, id_prefix=id_prefix))
        cur = end + len(close_tc)
    return calls


# ---------------------------------------------------------------------------
# Strict `StopFilter` and Incremental CJK-Safe `TokenStream`
# ---------------------------------------------------------------------------


class StopFilter:
    """Incremental stop-sequence filter applied strictly to `kind == 'text'` output strings."""

    def __init__(self, stops: Sequence[str] | None = None) -> None:
        raw = [s for s in (stops or ()) if s]
        if len(raw) > MAX_STOP_SEQUENCES:
            raise ValueError(f"At most {MAX_STOP_SEQUENCES} stop sequences supported, got {len(raw)}")
        for s in raw:
            if not isinstance(s, str):
                raise ValueError("Stop sequences must be strings")
            if len(s) > MAX_STOP_SEQUENCE_LEN:
                raise ValueError(f"Stop sequence length {len(s)} exceeds maximum {MAX_STOP_SEQUENCE_LEN}")
        self.stops: list[str] = raw
        self.buf: str = ""
        self.hit: str | None = None

    def feed(self, text: str) -> tuple[str, str | None]:
        """Feed `text` and return `(safe_emit, matched_stop_or_None)` with deterministic tie-breaking."""
        if not self.stops or not text:
            return text, None
        self.buf += text
        best_idx: int | None = None
        best_stop: str | None = None
        # Deterministic tie-break: earliest match index, then declared stop order.
        for s in self.stops:
            idx = self.buf.find(s)
            if idx >= 0 and (best_idx is None or idx < best_idx):
                best_idx = idx
                best_stop = s
        if best_idx is not None and best_stop is not None:
            out = self.buf[:best_idx]
            self.buf = ""
            self.hit = best_stop
            return out, best_stop

        keep = 0
        buf_len = len(self.buf)
        for s in self.stops:
            max_k = min(len(s) - 1, buf_len)
            for k in range(max_k, keep, -1):
                if self.buf.endswith(s[:k]):
                    keep = k
                    break
        cut = buf_len - keep
        out = self.buf[:cut]
        self.buf = self.buf[cut:]
        return out, None

    def flush(self) -> str:
        out = self.buf
        self.buf = ""
        return out


class TokenStream:
    """Incremental token -> `(kind, payload)` parser (`kind` in `{'thinking', 'text', 'tool'}`).

    Features:
    - `skip_special_tokens=False` + explicit EOS `stop_ids` filtering.
    - Bounded CJK-safe UTF-8 buffer: emits valid prefix immediately, compacts to `<= max_utf8_buffer`
      tokens, and force-flushes after `max_utf8_buffer` (4) consecutive stalled tokens so literal
      `U+FFFD` output never hangs the stream.
    - Buffers `<tool_call>...</tool_call>` only when `enable_tools=True`; flushes truncated
      `<tool_call>` blocks cleanly as `"text"` on `flush()` (e.g. `max_tokens` hit).
    """

    def __init__(
        self,
        tokenizer: TokenizerAdapter,
        *,
        stop_ids: Collection[int] = (),
        tools: Sequence[Mapping[str, Any]] | None = None,
        initial_mode: str = "thinking",
        enable_tools: bool = True,
        initial_tool_prefix: str = "",
        id_prefix: str = "call_",
        max_utf8_buffer: int = MAX_UTF8_BUFFER_TOKENS,
    ) -> None:
        self.tok = tokenizer
        self.stop_ids: frozenset[int] = frozenset(int(t) for t in stop_ids)
        self.tools = tools
        self.mode: str = initial_mode
        self.enable_tools: bool = bool(enable_tools)
        self.id_prefix: str = id_prefix
        self.max_utf8_buffer: int = max(1, int(max_utf8_buffer))

        self.think_end_id: int | None = tokenizer.token_to_id("</think>")
        self.tool_start_id: int | None = tokenizer.token_to_id("<tool_call>")
        self.tool_end_id: int | None = tokenizer.token_to_id("</tool_call>")

        self._buf: list[int] = []
        self._emitted: int = 0
        self._stall: int = 0
        self._tool_buf: list[int] = []
        self._tool_prefix: str = initial_tool_prefix
        self.truncated_tool_call: bool = False

    def _flush_utf8_buf(self) -> list[tuple[str, Any]]:
        if not self._buf:
            return []
        piece = self.tok.decode_ids(self._buf, skip_special_tokens=False)
        delta = piece[self._emitted :]
        self._buf = []
        self._emitted = 0
        self._stall = 0
        return [(self.mode, delta)] if delta else []

    def _finalize_tool_block(self, raw_body: str) -> list[tuple[str, Any]]:
        self.mode = "text"
        self._tool_buf = []
        self._tool_prefix = ""
        calls = parse_tool_call_body(raw_body, tools=self.tools, id_prefix=self.id_prefix)
        if calls:
            return [("tool", c) for c in calls]
        # Malformed <tool_call> with 0 valid <function=...> falls back to raw text rather than dropping output.
        return [("text", f"<tool_call>{raw_body}</tool_call>")]

    def _feed_tool_token(self, tok_id: int) -> list[tuple[str, Any]]:
        if self.tool_end_id is not None and tok_id == self.tool_end_id:
            body = self._tool_prefix + self.tok.decode_ids(self._tool_buf, skip_special_tokens=False)
            return self._finalize_tool_block(body)
        self._tool_buf.append(tok_id)
        if self.tool_end_id is None:
            decoded = self._tool_prefix + self.tok.decode_ids(self._tool_buf, skip_special_tokens=False)
            end_pos = decoded.find("</tool_call>")
            if end_pos >= 0:
                body = decoded[:end_pos]
                tail = decoded[end_pos + len("</tool_call>") :]
                events = self._finalize_tool_block(body)
                if tail:
                    events.append(("text", tail))
                return events
        return []

    def _decode_buffered_token(self, tok_id: int) -> list[tuple[str, Any]]:
        self._buf.append(tok_id)
        piece = self.tok.decode_ids(self._buf, skip_special_tokens=False)
        if not piece.endswith("\ufffd"):
            delta = piece[self._emitted :]
            self._buf = []
            self._emitted = 0
            self._stall = 0
            return [(self.mode, delta)] if delta else []

        safe_end = len(piece.rstrip("\ufffd"))
        events: list[tuple[str, Any]] = []
        if safe_end > self._emitted:
            events.append((self.mode, piece[self._emitted : safe_end]))
            self._emitted = safe_end
            self._stall = 0
            while len(self._buf) > self.max_utf8_buffer:
                self._buf.pop(0)
                shorter = self.tok.decode_ids(self._buf, skip_special_tokens=False)
                self._emitted = len(shorter.rstrip("\ufffd"))
            return events

        self._stall += 1
        if self._stall >= self.max_utf8_buffer:
            return self._flush_utf8_buf()
        return []

    def feed(self, tok_id: int) -> list[tuple[str, Any]]:
        t = int(tok_id)
        if t in self.stop_ids:
            return self.flush()
        if self.mode == "tool":
            return self._feed_tool_token(t)
        if self.mode == "thinking" and self.think_end_id is not None and t == self.think_end_id:
            ev = self._flush_utf8_buf()
            self.mode = "text"
            return ev
        if self.mode == "text" and self.enable_tools and self.tool_start_id is not None and t == self.tool_start_id:
            ev = self._flush_utf8_buf()
            self.mode = "tool"
            self._tool_buf = []
            self._tool_prefix = ""
            return ev
        return self._decode_buffered_token(t)

    def flush(self) -> list[tuple[str, Any]]:
        if self.mode == "tool":
            raw_body = self._tool_prefix + self.tok.decode_ids(self._tool_buf, skip_special_tokens=False)
            self._tool_buf = []
            self._tool_prefix = ""
            self.mode = "text"
            self.truncated_tool_call = True
            text = f"<tool_call>{raw_body}"
            return [("text", text)] if raw_body else [("text", "<tool_call>")]
        return self._flush_utf8_buf()


__all__ = [
    "ChatTemplateRenderer",
    "DEFAULT_REASONING_EFFORT",
    "MAX_STOP_SEQUENCES",
    "MAX_STOP_SEQUENCE_LEN",
    "MAX_UTF8_BUFFER_TOKENS",
    "StopFilter",
    "TokenStream",
    "TokenizerAdapter",
    "VALID_REASONING_EFFORTS",
    "anthropic_to_messages",
    "build_forced_tool_suffix",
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
