"""Sandboxed Qwen3.8 chat-template renderer, incremental TokenStream, StopFilter, and O(N) qwen3_coder XML parser.

Pure-runtime module (zero PyTorch, zero transformers, zero JAX) designed for Kaggle TPU v5e-8:
- Uses `jinja2.sandbox.ImmutableSandboxedEnvironment` with a no-op `_GenerationExtension`
  supporting `{%- generation %}...{%- endgeneration %}` from `Qwen/Qwen3.8-27B/chat_template.jinja`,
  exact HuggingFace `_tojson` semantics, `raise_exception`, and `strftime_now`.
- Enforces strict JSON parsing (rejecting NaN/Infinity and deep nesting > `MAX_JSON_DEPTH`).
- Resolves `(enable_thinking: bool, reasoning_effort: str, think_budget: int | None)` strictly in
  Python onto Qwen3.8's domain `("xhigh", "medium", "low")` — supporting Anthropic `output_config.effort`,
  `"max"` tier, and top-level `enable_thinking`, and never passing `None` into Jinja templates.
- Preserves canonical ByteLevel BPE merges (e.g. `\\n\\n`) on forced `tool_choice` prefixes by
  splitting at the last `<|im_start|>assistant` boundary without re-tokenizing long histories.
- Decodes incrementally with `skip_special_tokens=False`, explicit EOS `stop_ids` filtering,
  Turn-2 exact-prefix-cache structural newline normalization around `</think>`/`</tool_call>`,
  and a CJK-safe bounded UTF-8 buffer (max 4 consecutive stalled tokens, immune to literal U+FFFD).
- Parses parallel `qwen3_coder` XML `<tool_call>` blocks via a strictly O(N) cursor scanner
  (ReDoS-free, handles embedded `</parameter>`, `</function>`, and `</tool_call>` inside code,
  preserves Python indentation, and applies union-safe JSON coercion that never strips quotes
  from nullable/union string schemas).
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

from engine.config import strip_prompt_noise

VALID_REASONING_EFFORTS: tuple[str, ...] = ("xhigh", "medium", "low")
DEFAULT_REASONING_EFFORT: str = "xhigh"
MAX_STOP_SEQUENCES: int = 16
MAX_STOP_SEQUENCE_LEN: int = 256
MAX_UTF8_BUFFER_TOKENS: int = 4
MAX_JSON_DEPTH: int = 64
_MAX_SCHEMA_DEPTH: int = 32
_MAX_SCHEMA_NODES: int = 1024

_EFFORT_MAP: dict[str, str] = {
    "xhigh": "xhigh",
    "high": "xhigh",
    "max": "xhigh",
    "medium": "medium",
    "low": "low",
    "minimal": "low",
}

# Text-only v1 (Spec §1.3): reject multimodal content blocks cleanly with HTTP 400.
_MULTIMODAL_BLOCK_TYPES: frozenset[str] = frozenset(
    {"image", "image_url", "video", "video_url", "input_image", "input_audio", "audio", "document", "file"}
)


def _reject_non_finite_constant(token: str) -> NoReturn:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _check_json_depth(obj: Any, max_depth: int) -> None:
    """Iteratively validate container nesting depth to block RecursionError & tojson RAM amplification."""
    if not isinstance(obj, (dict, list)):
        return
    stack: list[tuple[Any, int]] = [(obj, 1)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"JSON nesting depth exceeds maximum allowed ({max_depth})")
        if isinstance(cur, dict):
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        else:
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))


def strict_json_loads(raw: str, *, max_depth: int = MAX_JSON_DEPTH) -> Any:
    """Parse JSON strictly rejecting NaN/Infinity constants and nesting deeper than `max_depth`."""
    try:
        parsed = json.loads(raw, parse_constant=_reject_non_finite_constant)
    except RecursionError as e:
        raise ValueError(f"JSON nesting depth exceeds maximum allowed ({max_depth})") from e
    _check_json_depth(parsed, max_depth)
    return parsed


def _tojson(
    v: Any,
    indent: int | None = None,
    ensure_ascii: bool = False,
    separators: tuple[str, str] | None = None,
    sort_keys: bool = False,
) -> str:
    """HuggingFace-compatible `tojson` Jinja filter (no HTML escaping, positional `indent` matching Jinja2)."""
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


def _extract_token_str(raw: Any, default: str) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, Mapping) and isinstance(raw.get("content"), str):
        return raw["content"]
    return default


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
            bos_token = _extract_token_str(tc.get("bos_token"), "")
            eos_token = _extract_token_str(tc.get("eos_token"), "<|im_end|>")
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
        except (jinja2.exceptions.TemplateError, TypeError) as e:
            raise ValueError(f"Chat template rendering failed: {e}") from e


def detect_initial_mode(rendered_prompt: str) -> str:
    """Detect whether the rendered assistant prompt begins inside `<think>` (`'thinking'`) or `'text'`.

    Inspects only the trailing assistant turn after the last `<|im_start|>assistant` because
    `enable_thinking=False` renders `<think>\\n\\n</think>\\n\\n` (which contains both tags).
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


def _optional_mapping(req: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = req.get(key)
    if val is None:
        return {}
    if not isinstance(val, Mapping):
        raise ValueError(f"{key} must be an object")
    return val


def _optional_bool(val: Any, name: str) -> bool | None:
    if val is None:
        return None
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean")
    return val


def _resolve_enable_thinking(
    req: Mapping[str, Any],
    ctk: Mapping[str, Any],
    th_type: Any,
) -> bool:
    ctk_flag = _optional_bool(ctk.get("enable_thinking"), "chat_template_kwargs.enable_thinking")
    if ctk_flag is not None:
        return ctk_flag
    top_flag = _optional_bool(req.get("enable_thinking"), "enable_thinking")
    if top_flag is not None:
        return top_flag
    return th_type != "disabled"


def _resolve_effort_and_toggle(
    raw_effort: Any,
    th: Mapping[str, Any],
    th_type: Any,
    default_effort: str,
) -> tuple[str, bool | None]:
    if raw_effort is not None:
        if not isinstance(raw_effort, str):
            raise ValueError("reasoning_effort must be a string")
        key = raw_effort.strip().lower()
        if key == "none":
            return default_effort, False
        mapped = _EFFORT_MAP.get(key)
        if mapped is None:
            raise ValueError(
                f"Unsupported reasoning_effort {raw_effort!r}; "
                "expected one of 'xhigh', 'high', 'max', 'medium', 'low', 'none'"
            )
        return mapped, None

    if th_type == "enabled" and th.get("budget_tokens") is not None:
        bt = _as_strict_int(th.get("budget_tokens"), "thinking.budget_tokens")
        if bt < 0:
            raise ValueError(f"thinking.budget_tokens must be >= 0, got {bt}")
        tier = "xhigh" if bt >= 8192 else ("medium" if bt >= 2048 else "low")
        return tier, None
    return default_effort, None


def _resolve_think_budget(
    req: Mapping[str, Any],
    th: Mapping[str, Any],
    th_type: Any,
    reasoning: Mapping[str, Any],
    default_budget: int | None,
) -> int | None:
    candidates: tuple[tuple[Any, str], ...] = (
        (th.get("budget_tokens") if th_type == "enabled" else None, "thinking.budget_tokens"),
        (req.get("thinking_budget"), "thinking_budget"),
        (reasoning.get("max_tokens"), "reasoning.max_tokens"),
        (default_budget, "default_budget"),
    )
    for raw_b, b_name in candidates:
        if raw_b is not None:
            b_int = _as_strict_int(raw_b, b_name)
            if b_int < 0:
                raise ValueError(f"{b_name} must be >= 0, got {b_int}")
            return b_int if b_int > 0 else None
    return None


def resolve_thinking_controls(
    req: Mapping[str, Any],
    *,
    default_effort: str = DEFAULT_REASONING_EFFORT,
    default_budget: int | None = None,
) -> tuple[bool, str, int | None]:
    """Resolve `(enable_thinking, reasoning_effort, think_budget)` cleanly onto Qwen3.8's valid domain."""
    ctk = _optional_mapping(req, "chat_template_kwargs")
    th = _optional_mapping(req, "thinking")
    reasoning = _optional_mapping(req, "reasoning")
    output_config = _optional_mapping(req, "output_config")

    th_type = th.get("type")
    if th_type is not None and th_type not in ("enabled", "disabled", "adaptive"):
        raise ValueError(f"Unsupported thinking.type: {th_type!r}")

    enable_thinking = _resolve_enable_thinking(req, ctk, th_type)
    raw_effort = (
        ctk.get("reasoning_effort")
        if ctk.get("reasoning_effort") is not None
        else req.get("reasoning_effort")
        if req.get("reasoning_effort") is not None
        else output_config.get("effort")
        if output_config.get("effort") is not None
        else reasoning.get("effort")
    )
    effort, effort_toggle = _resolve_effort_and_toggle(raw_effort, th, th_type, default_effort)
    if effort_toggle is False:
        enable_thinking = False

    think_budget = _resolve_think_budget(req, th, th_type, reasoning, default_budget) if enable_thinking else None
    return enable_thinking, effort, think_budget


def _declared_tool_names(tools: Sequence[Mapping[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    for t in tools or ():
        fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
        name = fn.get("name") if isinstance(fn, Mapping) else None
        if isinstance(name, str) and name:
            names.add(name)
    return names


def _parse_anthropic_tool_choice(tc: Any) -> tuple[str | None, bool]:
    if not isinstance(tc, Mapping):
        raise ValueError("Anthropic tool_choice must be an object")
    dp = _optional_bool(tc.get("disable_parallel_tool_use"), "tool_choice.disable_parallel_tool_use") is True
    kind = tc.get("type", "auto")
    if kind == "auto":
        return None, dp
    if kind in ("none", "any"):
        return str(kind), dp
    if kind == "tool":
        name = tc.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Anthropic tool_choice type='tool' requires a non-empty 'name'")
        return name, dp
    raise ValueError(f"Unsupported Anthropic tool_choice.type: {kind!r}")


def _parse_openai_tool_choice(tc: Any) -> str | None:
    if isinstance(tc, str):
        mapping: dict[str, str | None] = {"auto": None, "none": "none", "required": "any"}
        if tc not in mapping:
            raise ValueError(f"Unsupported OpenAI tool_choice: {tc!r}")
        return mapping[tc]
    if isinstance(tc, Mapping):
        fn = tc.get("function")
        if tc.get("type") == "function" and isinstance(fn, Mapping) and isinstance(fn.get("name"), str) and fn["name"]:
            return fn["name"]
        raise ValueError("OpenAI object tool_choice must specify type='function' and function.name")
    raise ValueError("OpenAI tool_choice must be a string or object")


def tool_choice_of(
    req: Mapping[str, Any],
    api: str,
    tools: Sequence[Mapping[str, Any]] | None,
) -> tuple[str | None, bool]:
    """Parse `(choice, disable_parallel)` and validate named choices against declared `tools`."""
    tc = req.get("tool_choice")
    disable_parallel = False
    if api == "openai":
        ptc = _optional_bool(req.get("parallel_tool_calls"), "parallel_tool_calls")
        if ptc is False:
            disable_parallel = True

    if tc is None:
        return None, disable_parallel

    if api == "anthropic":
        choice, dp = _parse_anthropic_tool_choice(tc)
        disable_parallel = disable_parallel or dp
    else:
        choice = _parse_openai_tool_choice(tc)

    declared = _declared_tool_names(tools)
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
    tokenized only once while the assistant suffix gets exact BPE `\\n\\n` merging.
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


def _require_optional_str(val: Any, name: str) -> str:
    if val is None:
        return ""
    if not isinstance(val, str):
        raise ValueError(f"{name} must be a string")
    return val


def _extract_text_content(
    content: Any,
    *,
    strip_noise: bool,
    allow_none: bool,
    field_name: str,
) -> str:
    if content is None:
        if allow_none:
            return ""
        raise ValueError(f"{field_name} must be a string or list of content blocks")
    if isinstance(content, str):
        return strip_prompt_noise(content) if strip_noise else content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if not isinstance(blk, Mapping):
                raise ValueError(f"{field_name} items must be objects")
            _reject_multimodal_block(blk)
            if blk.get("type") == "text":
                txt = _require_optional_str(blk.get("text"), f"{field_name} text")
                parts.append(strip_prompt_noise(txt) if strip_noise else txt)
        return "\n".join(parts)
    raise ValueError(f"{field_name} must be a string or list of content blocks")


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


def _extract_anthropic_tool_result_text(content: Any, *, is_error: bool = False) -> str:
    # Never run `strip_prompt_noise` on tool results: coding agents return verbatim source code.
    txt = _extract_text_content(content, strip_noise=False, allow_none=True, field_name="tool_result content")
    if is_error:
        return f"[ERROR]\n{txt}" if txt else "[ERROR]"
    return txt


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
            raw_t = _require_optional_str(block.get("text"), "Anthropic text block 'text'")
            cleaned = strip_prompt_noise(raw_t)
            if cleaned.strip():
                texts.append(cleaned)
        elif btype == "tool_result":
            is_err = _optional_bool(block.get("is_error"), "tool_result.is_error") is True
            results.append(
                {
                    "role": "tool",
                    "content": _extract_anthropic_tool_result_text(block.get("content", ""), is_error=is_err),
                    "tool_call_id": _require_optional_str(block.get("tool_use_id"), "tool_result.tool_use_id"),
                }
            )
    out = list(results)
    if texts:
        out.append({"role": "user", "content": "\n".join(texts)})
    elif not results:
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
            texts.append(_require_optional_str(block.get("text"), "Anthropic text block 'text'"))
        elif btype == "thinking":
            thinks.append(_require_optional_str(block.get("thinking"), "Anthropic thinking block 'thinking'"))
        elif btype == "redacted_thinking":
            continue
        elif btype == "tool_use":
            calls.append(_convert_anthropic_tool_use(block))
    msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(texts)}
    if thinks:
        msg["reasoning_content"] = "\n".join(thinks)
    if calls:
        msg["tool_calls"] = calls
    return msg


def _convert_anthropic_tool_use(block: Mapping[str, Any]) -> dict[str, Any]:
    name = block.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("Anthropic tool_use block requires non-empty 'name'")
    inp = block.get("input", {})
    if not isinstance(inp, Mapping):
        inp = {"_raw": inp}
    return {
        "id": _require_optional_str(block.get("id"), "tool_use.id"),
        "type": "function",
        "function": {"name": name, "arguments": dict(inp)},
    }


def _normalize_anthropic_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if raw_tools is None:
        return []
    if not isinstance(raw_tools, list):
        raise ValueError("'tools' must be a list")
    tools: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, Mapping):
            raise ValueError("Each tool definition must be an object")
        name = t.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Anthropic tool definition requires non-empty string 'name'")
        desc = _require_optional_str(t.get("description"), "tool.description")
        schema = t.get("input_schema")
        if schema is None:
            params: dict[str, Any] = {"type": "object", "properties": {}}
        elif isinstance(schema, Mapping):
            params = dict(schema)
        else:
            raise ValueError(f"Tool {name!r} input_schema must be an object")
        tools.append({"type": "function", "function": {"name": name, "description": desc, "parameters": params}})
    return tools


def anthropic_to_messages(req: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert an Anthropic `/v1/messages` request into `(messages, openai_tools)` for `ChatTemplateRenderer`."""
    raw_msgs = req.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("'messages' must be a non-empty list")

    msgs: list[dict[str, Any]] = []
    if req.get("system") is not None:
        sys_text = _extract_text_content(
            req["system"], strip_noise=True, allow_none=False, field_name="Anthropic 'system'"
        )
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
            cleaned = _extract_text_content(content, strip_noise=True, allow_none=False, field_name="system content")
            if cleaned.strip():
                msgs.append({"role": "system", "content": cleaned})
        else:
            raise ValueError(f"Unsupported Anthropic message role: {role!r}")

    return _merge_leading_system_messages(msgs), _normalize_anthropic_tools(req.get("tools"))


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


def _copy_openai_tool_calls(raw_tcs: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tcs, list):
        raise ValueError("message.tool_calls must be a list")
    copied: list[dict[str, Any]] = []
    for tc in raw_tcs:
        if not isinstance(tc, Mapping):
            raise ValueError("tool_call entries must be objects")
        fn = tc.get("function")
        if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError("tool_call.function must have a non-empty 'name'")
        copied.append(
            {
                "id": _require_optional_str(tc.get("id"), "tool_call.id"),
                "type": "function",
                "function": {
                    "name": fn["name"],
                    "arguments": _parse_openai_tool_arguments(fn.get("arguments")),
                },
            }
        )
    return copied


def _convert_openai_message(m: Mapping[str, Any], *, seen_non_system: bool) -> tuple[dict[str, Any], bool]:
    raw_role = m.get("role")
    if raw_role == "developer":
        # Leading developer messages become system; mid-conversation developer messages become user
        # because Qwen3.8's chat template rejects non-leading system messages.
        role = "user" if seen_non_system else "system"
    else:
        role = raw_role
    if role not in ("system", "user", "assistant", "tool"):
        raise ValueError(f"Unsupported OpenAI message role: {raw_role!r}")

    strip_noise = role in ("system", "user")
    content_str = _extract_text_content(
        m.get("content"), strip_noise=strip_noise, allow_none=True, field_name="Message content"
    )
    out_m: dict[str, Any] = {"role": role, "content": content_str}
    if role == "tool" and m.get("tool_call_id") is not None:
        out_m["tool_call_id"] = _require_optional_str(m.get("tool_call_id"), "tool_call_id")
    if m.get("name") is not None:
        out_m["name"] = _require_optional_str(m.get("name"), "message.name")

    rc = m.get("reasoning_content")
    if rc is None and isinstance(m.get("reasoning"), str):
        rc = m["reasoning"]
    if isinstance(rc, str) and rc:
        out_m["reasoning_content"] = rc

    if m.get("tool_calls"):
        out_m["tool_calls"] = _copy_openai_tool_calls(m["tool_calls"])

    return out_m, seen_non_system or (role != "system")


def _normalize_openai_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if raw_tools is None:
        return []
    if not isinstance(raw_tools, list):
        raise ValueError("'tools' must be a list")
    tools: list[dict[str, Any]] = []
    for t in raw_tools:
        if not isinstance(t, Mapping):
            raise ValueError("Each tool definition must be an object")
        fn = t.get("function")
        if t.get("type") not in (None, "function") or not isinstance(fn, Mapping):
            raise ValueError("OpenAI tool definition must specify type='function' and object 'function'")
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("OpenAI tool.function requires non-empty string 'name'")
        desc = _require_optional_str(fn.get("description"), "tool.function.description")
        params = fn.get("parameters")
        if params is not None and not isinstance(params, Mapping):
            raise ValueError(f"Tool {name!r} parameters must be an object")
        entry: dict[str, Any] = {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": dict(params) if isinstance(params, Mapping) else {"type": "object", "properties": {}},
            },
        }
        tools.append(entry)
    return tools


def openai_to_messages(req: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert an OpenAI `/v1/chat/completions` request into `(messages, tools)` without mutating `req`."""
    raw_msgs = req.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("'messages' must be a non-empty list")

    msgs: list[dict[str, Any]] = []
    seen_non_system = False
    for m in raw_msgs:
        if not isinstance(m, Mapping):
            raise ValueError("Each message must be an object")
        out_m, seen_non_system = _convert_openai_message(m, seen_non_system=seen_non_system)
        msgs.append(out_m)

    return _merge_leading_system_messages(msgs), _normalize_openai_tools(req.get("tools"))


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
    """Iteratively collect JSON Schema types across `type`, `anyOf`, and `oneOf` (RecursionError-proof)."""
    if not isinstance(prop_schema, Mapping):
        return set()
    allowed: set[str] = set()
    stack: list[tuple[Mapping[str, Any], int]] = [(prop_schema, 0)]
    visited = 0
    while stack and visited < _MAX_SCHEMA_NODES:
        cur, depth = stack.pop()
        visited += 1
        t = cur.get("type")
        if isinstance(t, str):
            allowed.add(t)
        elif isinstance(t, list):
            for item in t:
                if isinstance(item, str):
                    allowed.add(item)
        if depth >= _MAX_SCHEMA_DEPTH:
            continue
        for union_key in ("anyOf", "oneOf"):
            variants = cur.get(union_key)
            if isinstance(variants, list):
                for variant in variants:
                    if isinstance(variant, Mapping):
                        stack.append((variant, depth + 1))
    return allowed


def _matches_string_enum_or_const(prop_schema: Mapping[str, Any] | None, raw: str) -> bool:
    if not isinstance(prop_schema, Mapping):
        return False
    const_val = prop_schema.get("const")
    if isinstance(const_val, str) and const_val == raw:
        return True
    enum_vals = prop_schema.get("enum")
    if isinstance(enum_vals, list) and any(isinstance(v, str) and v == raw for v in enum_vals):
        return True
    return False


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
    """Union-safe JSON coercion matching `parameters`/`input_schema` without stripping string quotes."""
    allowed = _collect_schema_types(prop_schema)
    if allowed == {"string"} or _matches_string_enum_or_const(prop_schema, raw):
        return raw

    stripped = raw.strip()
    if "boolean" in allowed and stripped in ("True", "False"):
        return stripped == "True"

    try:
        parsed = strict_json_loads(raw)
    except ValueError:
        return raw

    # CRITICAL: qwen3_coder XML bodies are raw unquoted text — NEVER unwrap JSON string literals
    # (prevents stripping literal quotes/escapes on nullable `["string", "null"]` or `anyOf` schemas).
    if isinstance(parsed, str):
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
            if q == n or body.startswith(fn_open, q):
                matched_close = c_idx
                next_cur = q
                break
            if body.startswith("</tool_call>", q):
                after_tc = _skip_ws(body, q + len("</tool_call>"))
                if after_tc == n or body.startswith("<tool_call>", after_tc):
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


def _is_preceded_by_fn_close(text: str, start: int, end_idx: int) -> bool:
    p = end_idx - 1
    while p >= start and text[p].isspace():
        p -= 1
    return text.endswith("</function>", start, p + 1)


def _find_matching_tool_call_end(text: str, body_start: int) -> int:
    """Locate the closing `</tool_call>` in O(N) time, skipping embedded `</tool_call>` inside code args."""
    close_tc = "</tool_call>"
    open_tc = "<tool_call>"
    close_len = len(close_tc)
    n = len(text)
    search = body_start
    first_close = -1
    last_fn_close = -1
    while search < n:
        c_idx = text.find(close_tc, search)
        if c_idx < 0:
            break
        if first_close < 0:
            first_close = c_idx
        if _is_preceded_by_fn_close(text, body_start, c_idx):
            q = _skip_ws(text, c_idx + close_len)
            if q == n or text.startswith(open_tc, q):
                return c_idx
            last_fn_close = c_idx
        search = c_idx + close_len
    return last_fn_close if last_fn_close >= 0 else first_close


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
        end = _find_matching_tool_call_end(text, body_start)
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


class _Utf8TokenDecoder:
    """Incremental CJK-safe bounded UTF-8 token decoder (`skip_special_tokens=False`)."""

    def __init__(self, tok: TokenizerAdapter, max_utf8_buffer: int) -> None:
        self.tok = tok
        self.max_utf8_buffer = max(1, int(max_utf8_buffer))
        self._buf: list[int] = []
        self._emitted: int = 0
        self._stall: int = 0

    def feed(self, tok_id: int) -> str:
        self._buf.append(tok_id)
        piece = self.tok.decode_ids(self._buf, skip_special_tokens=False)
        if not piece.endswith("\ufffd"):
            delta = piece[self._emitted :]
            self._buf = []
            self._emitted = 0
            self._stall = 0
            return delta

        safe_end = len(piece.rstrip("\ufffd"))
        if safe_end > self._emitted:
            out = piece[self._emitted : safe_end]
            self._emitted = safe_end
            self._stall = 0
            while len(self._buf) > self.max_utf8_buffer:
                self._buf.pop(0)
                shorter = self.tok.decode_ids(self._buf, skip_special_tokens=False)
                self._emitted = len(shorter.rstrip("\ufffd"))
            return out

        self._stall += 1
        if self._stall >= self.max_utf8_buffer:
            return self.flush()
        return ""

    def flush(self) -> str:
        if not self._buf:
            return ""
        piece = self.tok.decode_ids(self._buf, skip_special_tokens=False)
        delta = piece[self._emitted :]
        self._buf = []
        self._emitted = 0
        self._stall = 0
        return delta


class TokenStream:
    """Incremental token -> `(kind, payload)` parser (`kind` in `{'thinking', 'text', 'tool'}`).

    Features:
    - `skip_special_tokens=False` + explicit EOS `stop_ids` filtering.
    - Bounded CJK-safe UTF-8 decoding (max 4 consecutive stalled tokens, immune to literal U+FFFD).
    - Exact Turn-2 prefix-cache newline normalization: holds 1 trailing `\\n` in thinking mode
      (discarded on `</think>`), consumes up to 2 structural `\\n` immediately after `</think>`,
      and holds 1 structural `\\n` between consecutive `<tool_call>` blocks.
    - Dedicated token-ID fast-path (`</think>`, `<tool_call>`, `</tool_call>`) plus O(N) string
      fallback for synthetic tokenizers where marker IDs are absent.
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

        self._dec = _Utf8TokenDecoder(tokenizer, self.max_utf8_buffer)
        self._tool_dec = _Utf8TokenDecoder(tokenizer, self.max_utf8_buffer)
        self._tool_buf: list[int] = []
        self._tool_parts: list[str] = [initial_tool_prefix] if initial_tool_prefix else []
        self._tool_tail: str = initial_tool_prefix[-64:]
        self._tool_prefix: str = initial_tool_prefix
        self._tag_buf: str = ""
        self._hold_think_nl: bool = False
        self._skip_text_nl: int = 0
        self._expect_inter_tool_nl: bool = False
        self._hold_inter_tool_nl: bool = False
        self.truncated_tool_call: bool = False

    def _emit_thinking(self, text: str) -> list[tuple[str, Any]]:
        if not text:
            return []
        if self._hold_think_nl:
            text = "\n" + text
            self._hold_think_nl = False
        if text.endswith("\n"):
            self._hold_think_nl = True
            text = text[:-1]
        return [("thinking", text)] if text else []

    def _emit_text(self, text: str) -> list[tuple[str, Any]]:
        if not text:
            return []
        if self._skip_text_nl > 0:
            while self._skip_text_nl > 0 and text.startswith("\n"):
                text = text[1:]
                self._skip_text_nl -= 1
            if text:
                self._skip_text_nl = 0
        if not text:
            return []
        if self._expect_inter_tool_nl:
            self._expect_inter_tool_nl = False
            if text.startswith("\n"):
                self._hold_inter_tool_nl = True
                text = text[1:]
                if not text:
                    return []
        if self._hold_inter_tool_nl:
            text = "\n" + text
            self._hold_inter_tool_nl = False
        return [("text", text)]

    def _enter_text_from_think(self) -> None:
        self._hold_think_nl = False
        self.mode = "text"
        self._skip_text_nl = 2

    def _enter_tool_mode(self, initial_prefix: str = "") -> None:
        self._skip_text_nl = 0
        self._expect_inter_tool_nl = False
        self._hold_inter_tool_nl = False
        self.mode = "tool"
        self._tool_buf = []
        self._tool_dec = _Utf8TokenDecoder(self.tok, self.max_utf8_buffer)
        self._tool_prefix = initial_prefix
        self._tool_parts = [initial_prefix] if initial_prefix else []
        self._tool_tail = initial_prefix[-64:]

    def _finalize_tool_block(self, raw_body: str) -> list[tuple[str, Any]]:
        self.mode = "text"
        self._tool_buf = []
        self._tool_parts = []
        self._tool_tail = ""
        self._tool_prefix = ""
        calls = parse_tool_call_body(raw_body, tools=self.tools, id_prefix=self.id_prefix)
        if calls:
            self._expect_inter_tool_nl = True
            return [("tool", c) for c in calls]
        return [("text", f"<tool_call>{raw_body}</tool_call>")]

    def _feed_tool_token(self, tok_id: int) -> list[tuple[str, Any]]:
        if self.tool_end_id is not None:
            if tok_id == self.tool_end_id:
                body = self._tool_prefix + self.tok.decode_ids(self._tool_buf, skip_special_tokens=False)
                return self._finalize_tool_block(body)
            self._tool_buf.append(tok_id)
            return []

        # O(N) incremental string fallback when `tool_end_id is None`.
        delta = self._tool_dec.feed(tok_id)
        if not delta:
            return []
        self._tool_parts.append(delta)
        self._tool_tail = (self._tool_tail + delta)[-64:]
        if "</tool_call>" not in self._tool_tail:
            return []
        full = "".join(self._tool_parts)
        return self._try_close_tool_from_text(full)

    def _try_close_tool_from_text(self, full: str) -> list[tuple[str, Any]]:
        close_tc = "</tool_call>"
        if "<function=" not in full:
            end_pos = full.find(close_tc)
        else:
            end_pos = _find_matching_tool_call_end(full, 0)
            if end_pos >= 0 and not _is_preceded_by_fn_close(full, 0, end_pos):
                return []
        if end_pos < 0:
            return []
        body = full[:end_pos]
        tail = full[end_pos + len(close_tc) :]
        events = self._finalize_tool_block(body)
        if tail:
            events.extend(self._process_decoded_chunk(tail))
        return events

    def _scan_tag(self, pending: str, tag: str, emit_fn: Callable[[str], list[tuple[str, Any]]]) -> tuple[list[tuple[str, Any]], str | None]:
        buf = self._tag_buf + pending
        idx = buf.find(tag)
        if idx >= 0:
            self._tag_buf = ""
            return emit_fn(buf[:idx]), buf[idx + len(tag) :]
        keep = min(len(buf), len(tag) - 1)
        events = emit_fn(buf[:-keep]) if len(buf) > keep else []
        self._tag_buf = buf[-keep:] if keep else ""
        return events, None

    def _process_decoded_chunk(self, text: str) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        pending = text
        while pending:
            if self.mode == "thinking":
                if self.think_end_id is not None:
                    events.extend(self._emit_thinking(pending))
                    break
                ev, after = self._scan_tag(pending, "</think>", self._emit_thinking)
                events.extend(ev)
                if after is None:
                    break
                self._enter_text_from_think()
                pending = after
                continue
            if self.mode == "text":
                if not self.enable_tools or self.tool_start_id is not None:
                    events.extend(self._emit_text(pending))
                    break
                ev, after = self._scan_tag(pending, "<tool_call>", self._emit_text)
                events.extend(ev)
                if after is None:
                    break
                self._enter_tool_mode("")
                pending = after
                continue
            self._tool_prefix += pending
            self._tool_parts.append(pending)
            self._tool_tail = (self._tool_tail + pending)[-64:]
            if "</tool_call>" in self._tool_tail:
                events.extend(self._try_close_tool_from_text("".join(self._tool_parts)))
            break
        return events

    def feed(self, tok_id: int) -> list[tuple[str, Any]]:
        t = int(tok_id)
        if t in self.stop_ids:
            return self.flush()
        if self.mode == "tool":
            return self._feed_tool_token(t)
        if self.mode == "thinking" and self.think_end_id is not None and t == self.think_end_id:
            ev = self._emit_thinking(self._dec.flush())
            self._enter_text_from_think()
            return ev
        if self.mode == "text" and self.enable_tools and self.tool_start_id is not None and t == self.tool_start_id:
            ev = self._emit_text(self._dec.flush())
            self._enter_tool_mode("")
            return ev
        return self._process_decoded_chunk(self._dec.feed(t))

    def flush(self) -> list[tuple[str, Any]]:
        if self.mode == "tool":
            if self.tool_end_id is not None:
                raw_body = self._tool_prefix + self.tok.decode_ids(self._tool_buf, skip_special_tokens=False)
            else:
                tail = self._tool_dec.flush()
                if tail:
                    self._tool_parts.append(tail)
                raw_body = "".join(self._tool_parts)
            self._tool_buf = []
            self._tool_parts = []
            self._tool_tail = ""
            self._tool_prefix = ""
            self.mode = "text"
            self.truncated_tool_call = True
            return [("text", f"<tool_call>{raw_body}")] if raw_body else [("text", "<tool_call>")]

        events: list[tuple[str, Any]] = []
        rem = self._dec.flush()
        if rem:
            events.extend(self._process_decoded_chunk(rem))
        if self._tag_buf:
            tag_rem = self._tag_buf
            self._tag_buf = ""
            if self.mode == "thinking":
                events.extend(self._emit_thinking(tag_rem))
            else:
                events.extend(self._emit_text(tag_rem))
        if self.mode == "thinking" and self._hold_think_nl:
            self._hold_think_nl = False
            events.append(("thinking", "\n"))
        self._hold_inter_tool_nl = False
        self._expect_inter_tool_nl = False
        return events


__all__ = [
    "ChatTemplateRenderer",
    "DEFAULT_REASONING_EFFORT",
    "MAX_JSON_DEPTH",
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
