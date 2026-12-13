"""Hardened stdlib-only HTTP/SSE server for OpenAI (`/v1`) and Anthropic (`/v1/messages`).

Designed for Kaggle TPU v5e-8 behind Cloudflare Tunnel (Spec §5.3):
- Binds `127.0.0.1` by default, `HTTP/1.0` (one request per connection, clean SSE framing),
  `daemon_threads = True`, `allow_reuse_address = True`, `block_on_close = False`,
  `disable_nagle_algorithm = True`, `request_queue_size = 64`, and bounded connection semaphore.
- Enforces total header-read deadline (`10 s`, Slowloris -> 408), total body-read deadline (`30 s`)
  on every `sock.recv()` via `_DeadlineReader`, `Content-Length` bounds (`0 <= n <= 16 MiB`),
  RFC 9112 incremental `Transfer-Encoding: chunked` decoding (bounded chunk count), CWE-444
  anti-smuggling guards, and strict JSON depth validation.
- Authenticates via constant-time `hmac.compare_digest` over UTF-8 bytes (`Authorization: Bearer`
  or `x-api-key`) on all endpoints except public `GET /health` (which reads lock-safe/TTL-cached
  snapshots without calling `jax.live_arrays()` from HTTP threads).
- Submits requests to `Scheduler` BEFORE sending `200 OK` SSE headers so `429 QueueFullError`
  (`Retry-After: 5`) and `400 ValueError` return proper HTTP status codes even on `stream: true`,
  and guarantees `req.cancel()` on every post-submit error or disconnect (including `end_headers()`).
- Reports Anthropic `input_tokens` (uncached) + `cache_read_input_tokens` (reused) without
  double-counting for Claude Code, emits lazy `message_start` + `signature_delta` + coalesced SSE
  frames + 15s pings (`X-Accel-Buffering: no`), and supports OpenAI Chat & Completions with
  `stream_options.include_usage`, `echo`, and `prompt_tokens_details.cached_tokens`.
"""

from __future__ import annotations

import hmac
import json
import math
import queue
import socket
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from engine.scheduler import QueueFullError, QueueTimeoutError, Request, in_use_free_gb
from server.parsers import (
    ChatTemplateRenderer,
    StopFilter,
    TokenizerAdapter,
    TokenStream,
    anthropic_to_messages,
    build_forced_tool_suffix,
    detect_initial_mode,
    encode_prompt_with_suffix,
    openai_to_messages,
    resolve_thinking_controls,
    stops_of,
    strict_json_loads,
    tool_choice_of,
)

# Defaults aligned with Qwen/Qwen3.8-27B generation_config.json (Spec §5.3)
DEFAULT_TEMPERATURE: float = 1.0
DEFAULT_TOP_P: float = 0.95
DEFAULT_TOP_K: int = 20
DEFAULT_MAX_TOKENS: int = 32768
DEFAULT_KEEPALIVE_S: float = 15.0
DEFAULT_SOCKET_TIMEOUT_S: float = 30.0
DEFAULT_HEADER_TIMEOUT_S: float = 10.0
DEFAULT_MAX_CONNECTIONS: int = 64
MAX_BODY_BYTES: int = 16 * 1024 * 1024  # 16 MiB
MAX_TEMPERATURE: float = 100.0
_MIN_POSITIVE_TEMPERATURE: float = 1e-6
_MAX_CHUNK_LINE_BYTES: int = 4096
_MAX_TRAILER_LINES: int = 64
_MAX_CHUNKS: int = 65536
_HEALTH_CACHE_TTL_S: float = 2.0
_INT32_MAX: int = (1 << 31) - 1
_IDLE_SENTINEL = object()
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_POST_ROUTES = frozenset({"/v1/messages/count_tokens", "/v1/messages", "/v1/chat/completions", "/v1/completions"})
_THINK_WRAP_TEXT = "\n\nMy thinking budget is used up, so I will give the answer directly now.\n"
_OVERLOADED_503_BYTES = (
    b"HTTP/1.0 503 Service Unavailable\r\n"
    b"Content-Type: application/json; charset=utf-8\r\n"
    b"Connection: close\r\n"
    b'Content-Length: 74\r\n\r\n'
    b'{"error":{"type":"overloaded_error","message":"Too many open connections"}}'
)


class _ClientGone(Exception):
    """Raised when the remote client closes or times out during socket reads or response writes."""


class _HTTPError(Exception):
    """Structured HTTP error mapped to a JSON error body (or SSE error event if headers_sent)."""

    def __init__(
        self,
        status: int,
        err_type: str,
        message: str,
        headers: Sequence[tuple[str, str]] = (),
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.err_type = str(err_type)
        self.message = str(message)
        self.headers = tuple(headers)


class ServerContext:
    """Dependency-injected runtime context shared by all request handler threads (zero globals)."""

    def __init__(
        self,
        scheduler: Any,
        tokenizer: Any,
        renderer: ChatTemplateRenderer,
        *,
        model_name: str = "qwen3.8-27b",
        api_key: str = "",
        stop_ids: Sequence[int] | None = None,
        default_temperature: float = DEFAULT_TEMPERATURE,
        default_top_p: float = DEFAULT_TOP_P,
        default_top_k: int = DEFAULT_TOP_K,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
        default_think_budget: int | None = None,
        keepalive_s: float = DEFAULT_KEEPALIVE_S,
        socket_timeout_s: float = DEFAULT_SOCKET_TIMEOUT_S,
        header_timeout_s: float = DEFAULT_HEADER_TIMEOUT_S,
        max_body_bytes: int = MAX_BODY_BYTES,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        log: Callable[..., Any] = print,
    ) -> None:
        self.scheduler = scheduler
        self.tokenizer: TokenizerAdapter = (
            tokenizer if isinstance(tokenizer, TokenizerAdapter) else TokenizerAdapter(tokenizer)
        )
        self.renderer = renderer
        self.model_name = str(model_name)
        self.api_key = str(api_key or "")
        self._api_key_bytes: bytes = self.api_key.encode("utf-8")
        raw_stops = scheduler.stop_ids if stop_ids is None else stop_ids
        self.stop_ids: frozenset[int] = frozenset(int(t) for t in raw_stops)

        self.default_temperature = float(default_temperature)
        self.default_top_p = float(default_top_p)
        self.default_top_k = int(default_top_k)
        self.default_max_tokens = int(default_max_tokens)
        self.default_think_budget = default_think_budget
        self.keepalive_s = max(0.0, float(keepalive_s))
        self.socket_timeout_s = max(0.1, float(socket_timeout_s))
        self.header_timeout_s = max(0.1, float(header_timeout_s))
        self.max_body_bytes = max(1, int(max_body_bytes))
        self.max_connections = max(1, int(max_connections))
        self.log = log
        self.created_ts = int(time.time())

        if not self._api_key_bytes:
            self.log("WARNING: ServerContext initialized with empty api_key (authentication disabled)")

        self._stats_lock = threading.Lock()
        self.stats: dict[str, int] = {"requests": 0, "rejected": 0}
        self._health_lock = threading.Lock()
        self._health_hbm_cache: tuple[float, float | None, float | None] = (0.0, None, None)

        # Pre-compute validated thinking-budget wrap sequence (bounds-checked for mini-vocabs).
        vocab_size = self.vocab_size
        end_id = self.tokenizer.token_to_id("</think>")
        self.think_end_id: int | None = end_id if (end_id is not None and 0 <= end_id < vocab_size) else None
        if self.think_end_id is not None:
            raw_wrap = self.tokenizer.encode_ids(_THINK_WRAP_TEXT)
            valid_wrap = [t for t in raw_wrap if 0 <= t < vocab_size]
            self.think_wrap_ids: tuple[int, ...] = tuple(valid_wrap + [self.think_end_id])
        else:
            self.think_wrap_ids = ()

    @property
    def max_len(self) -> int:
        val = getattr(self.scheduler, "max_len", None)
        return int(val) if val is not None else int(self.scheduler.eng.cfg.max_len)

    @property
    def vocab_size(self) -> int:
        val = getattr(self.scheduler, "vocab_size", None)
        return int(val) if val is not None else int(self.scheduler.eng.cfg.vocab_size)

    @property
    def max_rendered_prompt_chars(self) -> int:
        return max(4 * 1024 * 1024, self.max_len * 32)

    def inc_stat(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self.stats[key] = self.stats.get(key, 0) + delta

    def snapshot_stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self.stats)

    def verify_api_key(self, auth_header: str, x_api_key: str) -> bool:
        if not self._api_key_bytes:
            return True
        if x_api_key and hmac.compare_digest(x_api_key.encode("utf-8"), self._api_key_bytes):
            return True
        if auth_header:
            parts = auth_header.split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                if hmac.compare_digest(parts[1].encode("utf-8"), self._api_key_bytes):
                    return True
        return False

    def health_payload(self) -> dict[str, Any]:
        """Build thread-safe `/health` JSON payload using Scheduler facade or TTL-cached fallback."""
        sched = self.scheduler
        if hasattr(sched, "health_snapshot"):
            snap = sched.health_snapshot()
            sched_state = snap.get("state", {})
            return {
                "status": "ok",
                "model": self.model_name,
                "layers": int(snap["layers"]),
                "max_len": int(snap["max_len"]),
                "max_streams": int(snap["max_streams"]),
                "max_sets": int(snap["max_sets"]),
                "max_queue": snap["max_queue"],
                "piece": int(snap["piece"]),
                "buckets": list(snap["buckets"]),
                "active": int(snap["active"]),
                "pending": int(snap["pending"]),
                "live_contexts": int(snap["live_contexts"]),
                "hbm_free_gb": _finite_or_none(snap.get("hbm_free_gb")),
                "hbm_free_in_use_gb": _finite_or_none(snap.get("hbm_free_in_use_gb")),
                **sched_state,
                **self.snapshot_stats(),
            }

        # Fallback for mock schedulers without `health_snapshot()`: TTL-cached HBM + retry-safe copy.
        now = time.monotonic()
        with self._health_lock:
            ts, hbm_free, hbm_in_use = self._health_hbm_cache
            if ts == 0.0 or (now - ts) >= _HEALTH_CACHE_TTL_S:
                d0 = sched.eng.mesh.devices.flat[0]
                hbm_free = _finite_or_none(sched.free_gb())
                hbm_in_use = _finite_or_none(in_use_free_gb(d0))
                self._health_hbm_cache = (now, hbm_free, hbm_in_use)
        sched_state = _copy_state_safe(sched.state)
        cfg = sched.eng.cfg
        return {
            "status": "ok",
            "model": self.model_name,
            "layers": int(cfg.num_hidden_layers),
            "max_len": int(cfg.max_len),
            "max_streams": int(sched.max_streams),
            "max_sets": int(sched.max_sets),
            "max_queue": sched.max_queue,
            "piece": int(sched.piece),
            "buckets": list(sched.prefill_buckets),
            "active": len(sched.active),
            "pending": len(sched.pending),
            "live_contexts": len(sched.live),
            "hbm_free_gb": hbm_free,
            "hbm_free_in_use_gb": hbm_in_use,
            **sched_state,
            **self.snapshot_stats(),
        }


# ---------------------------------------------------------------------------
# Strict Request Parameter & Formatting Helpers
# ---------------------------------------------------------------------------


def _copy_state_safe(state: Mapping[str, Any]) -> dict[str, Any]:
    for _ in range(8):
        try:
            snap = dict(state)
            break
        except RuntimeError:
            continue
    else:
        snap = {}
    return {k: v for k, v in snap.items() if not isinstance(v, float) or math.isfinite(v)}


def _parse_bool_param(raw: Any, default: bool, name: str) -> bool:
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise ValueError(f"{name} must be a boolean, got {type(raw).__name__}")
    return raw


def _parse_float_param(
    raw: Any,
    default: float,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(raw).__name__}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


def _parse_optional_int_param(
    raw: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    if raw is None:
        return None
    return _parse_required_int_param(raw, 0, name, min_val=min_val, max_val=max_val)


def _parse_required_int_param(
    raw: Any,
    default: int,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{name} must be an integer, got {type(raw).__name__}")
    val = int(raw)
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}")
    return val


def _resolve_sampling_params(req: Mapping[str, Any], ctx: ServerContext) -> tuple[float, float, int, int | None]:
    temperature = _parse_float_param(
        req.get("temperature"),
        ctx.default_temperature,
        "temperature",
        min_val=0.0,
        max_val=MAX_TEMPERATURE,
    )
    if 0.0 < temperature < _MIN_POSITIVE_TEMPERATURE:
        # Sub-1e-6 float32 temperatures overflow `logits / t` on-chip; clamp to greedy 0.0.
        temperature = 0.0
    top_p = _parse_float_param(req.get("top_p"), ctx.default_top_p, "top_p", min_val=0.0, max_val=1.0)
    top_k = _parse_required_int_param(req.get("top_k"), ctx.default_top_k, "top_k", min_val=0, max_val=_INT32_MAX)
    seed_raw = _parse_optional_int_param(req.get("seed"), "seed")
    seed = None if seed_raw is None else (seed_raw & 0xFFFFFFFF)
    return temperature, top_p, top_k, seed


def _resolve_max_new(raw_max: Any, prompt_len: int, ctx: ServerContext) -> int:
    avail = ctx.max_len - prompt_len - 1
    if avail <= 0:
        raise ValueError(f"Prompt length {prompt_len} leaves no room for generation (max_len={ctx.max_len})")
    if raw_max is None:
        return min(ctx.default_max_tokens, avail)
    req_max = _parse_required_int_param(raw_max, 0, "max_tokens", min_val=1)
    return min(req_max, avail)


def _parse_include_usage(body: Mapping[str, Any]) -> bool:
    stream_opts = body.get("stream_options")
    if stream_opts is None:
        return False
    if not isinstance(stream_opts, Mapping):
        raise ValueError("stream_options must be an object")
    return _parse_bool_param(stream_opts.get("include_usage"), False, "stream_options.include_usage")


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _format_sse(obj: Any, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {_json_dumps(obj)}\n\n"


def _finite_or_none(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, 3)


def _anthropic_stop_reason(r: Mapping[str, Any]) -> str:
    if r["stop"] == "length" and r["truncated_tool_call"]:
        return "max_tokens"
    if r["calls"]:
        return "tool_use"
    if r["stop"] == "length":
        return "max_tokens"
    if r["stop"] == "stop_sequence":
        return "stop_sequence"
    return "end_turn"


def _openai_finish_reason(r: Mapping[str, Any]) -> str:
    if r["stop"] == "length" and r["truncated_tool_call"]:
        return "length"
    if r["calls"]:
        return "tool_calls"
    return "length" if r["stop"] == "length" else "stop"


def _openai_usage(prompt_len: int, r: Mapping[str, Any]) -> dict[str, Any]:
    cached = min(int(r["reused"]), prompt_len)
    return {
        "prompt_tokens": prompt_len,
        "completion_tokens": int(r["out_len"]),
        "total_tokens": prompt_len + int(r["out_len"]),
        "prompt_tokens_details": {"cached_tokens": cached},
    }


def _parse_completions_prompt(raw: Any, ctx: ServerContext) -> tuple[list[int], str]:
    """Parse `/v1/completions` prompt (non-empty str, 1-item list[str], or non-empty list[int])."""
    if isinstance(raw, str):
        if not raw:
            raise ValueError("'prompt' must be non-empty")
        ids = ctx.tokenizer.encode_ids(raw)
        if not ids:
            raise ValueError("'prompt' encoded to zero tokens")
        return ids, raw

    if isinstance(raw, list) and raw:
        if all(isinstance(x, str) for x in raw):
            if len(raw) != 1 or not raw[0]:
                raise ValueError("Batch prompts (len > 1) or empty string prompts are not supported")
            ids = ctx.tokenizer.encode_ids(raw[0])
            if not ids:
                raise ValueError("'prompt' encoded to zero tokens")
            return ids, raw[0]
        if all(isinstance(x, int) and not isinstance(x, bool) for x in raw):
            vocab_size = ctx.vocab_size
            ids = [int(x) for x in raw]
            for t in ids:
                if t < 0 or t >= vocab_size:
                    raise ValueError(f"prompt token {t} out of vocab range [0, {vocab_size})")
            return ids, ctx.tokenizer.decode_ids(ids, skip_special_tokens=False)

    raise ValueError("'prompt' must be a non-empty string, single-element list of strings, or list of token IDs")


# ---------------------------------------------------------------------------
# Request Execution Bridge (Scheduler -> TokenStream -> StopFilter -> Events)
# ---------------------------------------------------------------------------


def _submit_request(
    ctx: ServerContext,
    full_ids: list[int],
    max_new: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int | None,
    rid: str,
    budget: tuple[int, int, tuple[int, ...]] | None,
) -> tuple[Request, queue.Queue[int | None]]:
    """Submit `Request` to `Scheduler` and surface synchronous validation / queue-full errors immediately."""
    q: queue.Queue[int | None] = queue.Queue()
    req = Request(
        full_ids,
        max_new,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        rid=rid,
        budget=budget,
        on_token=q.put,
        on_done=lambda: q.put(None),
    )
    ctx.scheduler.submit(req)
    # Fail synchronously BEFORE any 200 OK SSE headers are transmitted!
    if req.done.is_set() and req.error is not None:
        raise req.error
    return req, q


class _GenerationRunner:
    """Drains Scheduler token queue through `TokenStream` and `StopFilter` in strict O(N) time."""

    def __init__(
        self,
        ctx: ServerContext,
        req: Request,
        q: queue.Queue[int | None],
        *,
        tools: Sequence[Mapping[str, Any]] | None,
        stops: Sequence[str],
        initial_mode: str,
        enable_tools: bool,
        initial_tool_prefix: str,
        disable_parallel: bool,
        id_prefix: str,
        on_event: Callable[[str, Any, Request], None] | None = None,
        on_idle: Callable[[Request], None] | None = None,
        is_disconnected: Callable[[], bool] | None = None,
    ) -> None:
        self.req = req
        self.q = q
        self.disable_parallel = disable_parallel
        self.on_event = on_event
        self.on_idle = on_idle
        self.is_disconnected = is_disconnected
        self.keepalive = ctx.keepalive_s if ctx.keepalive_s > 0.0 else None
        self.last_activity = time.monotonic()

        self.ts = TokenStream(
            ctx.tokenizer,
            stop_ids=ctx.stop_ids,
            tools=tools,
            initial_mode=initial_mode,
            enable_tools=enable_tools,
            initial_tool_prefix=initial_tool_prefix,
            id_prefix=id_prefix,
        )
        self.sf = StopFilter(stops)
        self._collect_strings = on_event is None
        self.reasoning_parts: list[str] = []
        self.text_parts: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.out_len: int = 0
        self.stopped_by_seq: bool = False
        self.stopped_by_parallel: bool = False

    def _emit(self, kind: str, val: Any) -> None:
        self.last_activity = time.monotonic()
        if kind == "thinking":
            if self._collect_strings:
                self.reasoning_parts.append(val)
        elif kind == "text":
            if self._collect_strings:
                self.text_parts.append(val)
        else:
            self.calls.append(val)
        if self.on_event is not None:
            self.on_event(kind, val, self.req)

    def _route_events(self, events: list[tuple[str, Any]]) -> bool:
        for kind, val in events:
            if kind == "text":
                out, hit = self.sf.feed(val)
                if out:
                    self._emit("text", out)
                if hit is not None:
                    self.stopped_by_seq = True
                    return True
            else:
                held = self.sf.flush()
                if held:
                    self._emit("text", held)
                self._emit(kind, val)
                if kind == "tool" and self.disable_parallel:
                    self.stopped_by_parallel = True
                    return True
        return False

    def _next_wait_timeout(self) -> float | None:
        if self.keepalive is None:
            return 1.0 if (self._collect_strings and self.is_disconnected is not None) else None
        elapsed = time.monotonic() - self.last_activity
        return max(0.05, self.keepalive - elapsed)

    def _handle_idle_check(self) -> None:
        if self._collect_strings and self.is_disconnected is not None and self.is_disconnected():
            raise _ClientGone("Client disconnected during non-streaming generation")
        if self.on_idle is None:
            return
        if self.keepalive is None or (time.monotonic() - self.last_activity) >= self.keepalive:
            self.last_activity = time.monotonic()
            self.on_idle(self.req)

    def _maybe_send_keepalive(self) -> None:
        if self.on_idle is not None and self.keepalive is not None:
            if (time.monotonic() - self.last_activity) >= self.keepalive:
                self.last_activity = time.monotonic()
                self.on_idle(self.req)

    def _drain_queue(self) -> None:
        while True:
            try:
                item = self.q.get(timeout=self._next_wait_timeout())
            except queue.Empty:
                item = _IDLE_SENTINEL

            if item is None:
                return
            if item is _IDLE_SENTINEL:
                self._handle_idle_check()
                continue
            if self.stopped_by_seq or self.stopped_by_parallel:
                continue

            self.out_len += 1
            if self._route_events(self.ts.feed(int(item))):
                self.req.cancel()
                continue
            self._maybe_send_keepalive()

    def _finalize(self) -> dict[str, Any]:
        self.req.done.wait(timeout=5.0)
        if self.req.error is not None:
            raise self.req.error

        if self.stopped_by_seq:
            reason = "stop_sequence"
        elif self.stopped_by_parallel:
            reason = "stop"
        else:
            reason = self.req.stop_reason or "stop"
            if reason == "cancelled":
                raise _HTTPError(503, "overloaded_error", "Request cancelled by server")
            # Drain TokenStream.flush() BEFORE StopFilter.flush() so held UTF-8 bytes
            # and truncated <tool_call> blocks are emitted cleanly on max_tokens ("length").
            if self._route_events(self.ts.flush()):
                reason = "stop_sequence"
            if not self.stopped_by_seq:
                held = self.sf.flush()
                if held:
                    self._emit("text", held)

        return {
            "reasoning": "".join(self.reasoning_parts) if self._collect_strings else "",
            "text": "".join(self.text_parts) if self._collect_strings else "",
            "calls": self.calls,
            "out_len": self.out_len,
            "stop": reason,
            "stop_sequence": self.sf.hit,
            "truncated_tool_call": self.ts.truncated_tool_call,
            "reused": int(self.req.reused),
            "prefill_s": float(self.req.prefill_s),
            "decode_s": float(self.req.decode_s),
        }

    def run(self) -> dict[str, Any]:
        try:
            self._drain_queue()
        except BaseException:
            self.req.cancel()
            raise
        return self._finalize()


def _consume_generation(
    ctx: ServerContext,
    req: Request,
    q: queue.Queue[int | None],
    *,
    tools: Sequence[Mapping[str, Any]] | None,
    stops: Sequence[str],
    initial_mode: str,
    enable_tools: bool,
    initial_tool_prefix: str,
    disable_parallel: bool,
    id_prefix: str,
    on_event: Callable[[str, Any, Request], None] | None = None,
    on_idle: Callable[[Request], None] | None = None,
    is_disconnected: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    return _GenerationRunner(
        ctx,
        req,
        q,
        tools=tools,
        stops=stops,
        initial_mode=initial_mode,
        enable_tools=enable_tools,
        initial_tool_prefix=initial_tool_prefix,
        disable_parallel=disable_parallel,
        id_prefix=id_prefix,
        on_event=on_event,
        on_idle=on_idle,
        is_disconnected=is_disconnected,
    ).run()


# ---------------------------------------------------------------------------
# Deadline-Enforced Socket Reader & RFC 9112 Chunked Body Reader
# ---------------------------------------------------------------------------


class _DeadlineReader:
    """Direct socket reader enforcing monotonic total deadlines on EVERY `recv()` call.

    Eliminates Python `io.BufferedReader.read()`/`readline()` Slowloris bypasses on both
    pre-authentication HTTP headers and chunked/Content-Length request bodies.
    """

    def __init__(self, sock: socket.socket, *, default_timeout_s: float) -> None:
        self._sock = sock
        self._default_timeout_s = default_timeout_s
        self._deadline: float | None = None
        self._buf = bytearray()

    def set_deadline(self, deadline: float | None) -> None:
        self._deadline = deadline
        if deadline is None:
            try:
                self._sock.settimeout(self._default_timeout_s)
            except OSError:
                pass

    def _recv_once(self, max_bytes: int) -> bytes:
        if self._deadline is not None:
            rem = self._deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("Read deadline exceeded")
            self._sock.settimeout(rem)
        return self._sock.recv(max_bytes)

    def readline(self, limit: int = -1) -> bytes:
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0 and (limit < 0 or nl + 1 <= limit):
                line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return line
            if limit >= 0 and len(self._buf) >= limit:
                line = bytes(self._buf[:limit])
                del self._buf[:limit]
                return line
            want = 8192 if limit < 0 else min(8192, max(1, limit - len(self._buf)))
            chunk = self._recv_once(want)
            if not chunk:
                line = bytes(self._buf)
                self._buf.clear()
                return line
            self._buf.extend(chunk)

    def read_exact(self, n: int) -> bytes:
        if n <= 0:
            return b""
        out = bytearray()
        remaining = n
        if self._buf:
            take = min(remaining, len(self._buf))
            out.extend(self._buf[:take])
            del self._buf[:take]
            remaining -= take
        while remaining > 0:
            chunk = self._recv_once(min(remaining, 65536))
            if not chunk:
                raise EOFError("Unexpected EOF")
            if len(chunk) <= remaining:
                out.extend(chunk)
                remaining -= len(chunk)
            else:
                out.extend(chunk[:remaining])
                self._buf.extend(chunk[remaining:])
                remaining = 0
        return bytes(out)

    def is_peer_closed(self) -> bool:
        """Non-blocking FIN/RST check used to cancel abandoned non-streaming requests early."""
        if self._buf or not hasattr(socket, "MSG_DONTWAIT"):
            return False
        try:
            peek = self._sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            return peek == b""
        except BlockingIOError:
            return False
        except OSError:
            return True

    def close(self) -> None:
        return


class _ChunkedBodyReader:
    """Hardened HTTP body reader supporting Content-Length and RFC 9112 chunked transfer."""

    def __init__(self, reader: _DeadlineReader, *, max_bytes: int, timeout_s: float) -> None:
        self.reader = reader
        self.max_bytes = max_bytes
        self.timeout_s = timeout_s

    def _read_exact(self, n: int) -> bytes:
        try:
            return self.reader.read_exact(n)
        except TimeoutError as e:
            raise _HTTPError(408, "timeout_error", "Request body read timed out") from e
        except EOFError as e:
            raise _HTTPError(400, "invalid_request_error", "Unexpected EOF while reading request body") from e
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            raise _ClientGone(str(e)) from None

    def _readline_bounded(self, max_len: int) -> bytes:
        try:
            line = self.reader.readline(max_len + 1)
        except TimeoutError as e:
            raise _HTTPError(408, "timeout_error", "Request body read timed out") from e
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            raise _ClientGone(str(e)) from None
        if not line:
            raise _HTTPError(400, "invalid_request_error", "Unexpected EOF in chunked body")
        if len(line) > max_len or not line.endswith(b"\n"):
            raise _HTTPError(400, "invalid_request_error", "Malformed or overly long chunk header line")
        return line

    def _parse_chunk_size(self, raw_line: bytes) -> int:
        if not raw_line.endswith(b"\r\n"):
            raise _HTTPError(400, "invalid_request_error", "Chunk size line missing CRLF")
        # RFC 9112 §7.1.1: allow optional trailing SP/HTAB before chunk-ext `;`, reject leading whitespace.
        size_token = raw_line[:-2].split(b";", 1)[0].rstrip(b" \t")
        try:
            hex_str = size_token.decode("ascii")
        except UnicodeDecodeError as e:
            raise _HTTPError(400, "invalid_request_error", "Non-ASCII chunk size") from e
        if not (1 <= len(hex_str) <= 8) or not all(c in _HEX_CHARS for c in hex_str):
            raise _HTTPError(400, "invalid_request_error", f"Invalid chunk size: {hex_str[:32]!r}")
        return int(hex_str, 16)

    def _read_chunked(self) -> bytes:
        out = bytearray()
        chunks_seen = 0
        while True:
            raw_line = self._readline_bounded(_MAX_CHUNK_LINE_BYTES)
            chunk_size = self._parse_chunk_size(raw_line)
            if chunk_size == 0:
                for _ in range(_MAX_TRAILER_LINES + 1):
                    if self._readline_bounded(_MAX_CHUNK_LINE_BYTES) == b"\r\n":
                        return bytes(out)
                raise _HTTPError(400, "invalid_request_error", "Too many chunked trailer lines")

            chunks_seen += 1
            if chunks_seen > _MAX_CHUNKS:
                raise _HTTPError(400, "invalid_request_error", f"Too many chunks (> {_MAX_CHUNKS})")
            if len(out) + chunk_size > self.max_bytes:
                raise _HTTPError(413, "payload_too_large", f"Request body exceeds limit of {self.max_bytes} bytes")
            out.extend(self._read_exact(chunk_size))
            if self._read_exact(2) != b"\r\n":
                raise _HTTPError(400, "invalid_request_error", "Chunk data missing trailing CRLF")

    def read_json(self, headers: Any) -> dict[str, Any]:
        te_headers = headers.get_all("Transfer-Encoding") or []
        cl_headers = headers.get_all("Content-Length") or []
        if te_headers and cl_headers:
            raise _HTTPError(400, "invalid_request_error", "Both Transfer-Encoding and Content-Length present")
        if len(cl_headers) > 1:
            raise _HTTPError(400, "invalid_request_error", "Multiple Content-Length headers are not allowed")

        self.reader.set_deadline(time.monotonic() + self.timeout_s)
        try:
            if te_headers:
                encodings = [tok.strip().lower() for h in te_headers for tok in h.split(",") if tok.strip()]
                if encodings != ["chunked"]:
                    raise _HTTPError(400, "invalid_request_error", f"Unsupported Transfer-Encoding: {encodings!r}")
                raw = self._read_chunked()
            elif cl_headers:
                cl_str = cl_headers[0].strip()
                if not cl_str or not cl_str.isascii() or not cl_str.isdigit():
                    raise _HTTPError(400, "invalid_request_error", f"Invalid Content-Length: {cl_str[:32]!r}")
                n = int(cl_str)
                if n > self.max_bytes:
                    raise _HTTPError(
                        413, "payload_too_large", f"Content-Length {n} exceeds limit of {self.max_bytes} bytes"
                    )
                raw = self._read_exact(n) if n > 0 else b""
            else:
                raw = b""
        finally:
            self.reader.set_deadline(None)

        if not raw:
            return {}
        try:
            parsed = strict_json_loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            raise _HTTPError(400, "invalid_request_error", f"Invalid JSON body: {e}") from e
        if not isinstance(parsed, dict):
            raise _HTTPError(400, "invalid_request_error", "JSON request body must be an object")
        return parsed


# ---------------------------------------------------------------------------
# Protocol SSE Writers (Coalesced Frames, Decoupled from BaseHTTPRequestHandler)
# ---------------------------------------------------------------------------


class _AnthropicSSEWriter:
    """Claude Code Anthropic `/v1/messages` SSE writer with lazy `message_start` and frame coalescing."""

    def __init__(self, raw_write: Callable[[bytes | str], None], *, rid: str, model: str, base_len: int) -> None:
        self._raw = raw_write
        self.rid = rid
        self.model = model
        self.base_len = base_len
        self.started = False
        self.idx = -1
        self.open_kind: str | None = None

    def _start_frame(self, reused: int) -> str:
        if self.started:
            return ""
        self.started = True
        cached = min(int(reused), self.base_len)
        uncached = self.base_len - cached
        return _format_sse(
            {
                "type": "message_start",
                "message": {
                    "id": self.rid,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": uncached,
                        "cache_read_input_tokens": cached,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": 0,
                    },
                },
            },
            "message_start",
        )

    def _close_frames(self) -> str:
        if self.open_kind is None:
            return ""
        parts: list[str] = []
        if self.open_kind == "thinking":
            parts.append(
                _format_sse(
                    {
                        "type": "content_block_delta",
                        "index": self.idx,
                        "delta": {"type": "signature_delta", "signature": ""},
                    },
                    "content_block_delta",
                )
            )
        parts.append(_format_sse({"type": "content_block_stop", "index": self.idx}, "content_block_stop"))
        self.open_kind = None
        return "".join(parts)

    def _open_frame(self, kind: str) -> str:
        self.idx += 1
        self.open_kind = kind
        blk = (
            {"type": "thinking", "thinking": "", "signature": ""}
            if kind == "thinking"
            else {"type": "text", "text": ""}
        )
        return _format_sse({"type": "content_block_start", "index": self.idx, "content_block": blk}, "content_block_start")

    def on_idle(self, _req: Request) -> None:
        if self.started:
            self._raw(_format_sse({"type": "ping"}, "ping"))
        else:
            self._raw(b": keep-alive\n\n")

    def on_event(self, kind: str, val: Any, req: Request) -> None:
        parts = [self._start_frame(req.reused)]
        if kind in ("thinking", "text"):
            if self.open_kind != kind:
                parts.append(self._close_frames())
                parts.append(self._open_frame(kind))
            delta = {"type": "thinking_delta", "thinking": val} if kind == "thinking" else {"type": "text_delta", "text": val}
            parts.append(
                _format_sse({"type": "content_block_delta", "index": self.idx, "delta": delta}, "content_block_delta")
            )
        else:
            parts.append(self._close_frames())
            self.idx += 1
            parts.append(
                _format_sse(
                    {
                        "type": "content_block_start",
                        "index": self.idx,
                        "content_block": {"type": "tool_use", "id": val["id"], "name": val["name"], "input": {}},
                    },
                    "content_block_start",
                )
            )
            parts.append(
                _format_sse(
                    {
                        "type": "content_block_delta",
                        "index": self.idx,
                        "delta": {"type": "input_json_delta", "partial_json": _json_dumps(val["input"])},
                    },
                    "content_block_delta",
                )
            )
            parts.append(_format_sse({"type": "content_block_stop", "index": self.idx}, "content_block_stop"))
        self._raw("".join(parts))

    def finish(self, req: Request, r: Mapping[str, Any]) -> None:
        parts = [self._start_frame(req.reused)]
        if self.idx == -1:
            parts.append(self._open_frame("text"))
        parts.append(self._close_frames())
        cached = min(int(r["reused"]), self.base_len)
        uncached = self.base_len - cached
        parts.append(
            _format_sse(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": _anthropic_stop_reason(r), "stop_sequence": r["stop_sequence"]},
                    "usage": {
                        "input_tokens": uncached,
                        "cache_read_input_tokens": cached,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": int(r["out_len"]),
                    },
                },
                "message_delta",
            )
        )
        parts.append(_format_sse({"type": "message_stop"}, "message_stop"))
        self._raw("".join(parts))


class _OpenAIChatSSEWriter:
    """OpenAI `/v1/chat/completions` SSE writer with coalesced role/finish/usage frames."""

    def __init__(
        self,
        raw_write: Callable[[bytes | str], None],
        *,
        rid: str,
        created: int,
        model: str,
        base_len: int,
        include_usage: bool,
    ) -> None:
        self._raw = raw_write
        self.rid = rid
        self.created = created
        self.model = model
        self.base_len = base_len
        self.include_usage = include_usage
        self.role_sent = False
        self.tool_idx = 0

    def _chunk_frame(self, delta: dict[str, Any], finish: str | None = None) -> str:
        return _format_sse(
            {
                "id": self.rid,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
        )

    def _role_frame(self) -> str:
        if self.role_sent:
            return ""
        self.role_sent = True
        return self._chunk_frame({"role": "assistant"})

    def on_idle(self, _req: Request) -> None:
        self._raw(b": keep-alive\n\n")

    def on_event(self, kind: str, val: Any, _req: Request) -> None:
        parts = [self._role_frame()]
        if kind == "thinking":
            parts.append(self._chunk_frame({"reasoning_content": val}))
        elif kind == "text":
            parts.append(self._chunk_frame({"content": val}))
        else:
            idx = self.tool_idx
            self.tool_idx = idx + 1
            parts.append(
                self._chunk_frame(
                    {
                        "tool_calls": [
                            {
                                "index": idx,
                                "id": val["id"],
                                "type": "function",
                                "function": {"name": val["name"], "arguments": _json_dumps(val["input"])},
                            }
                        ]
                    }
                )
            )
        self._raw("".join(parts))

    def finish(self, r: Mapping[str, Any]) -> None:
        parts = [self._role_frame(), self._chunk_frame({}, _openai_finish_reason(r))]
        if self.include_usage:
            parts.append(
                _format_sse(
                    {
                        "id": self.rid,
                        "object": "chat.completion.chunk",
                        "created": self.created,
                        "model": self.model,
                        "choices": [],
                        "usage": _openai_usage(self.base_len, r),
                    }
                )
            )
        parts.append("data: [DONE]\n\n")
        self._raw("".join(parts))


# ---------------------------------------------------------------------------
# Hardened Stdlib HTTP Handler & ThreadingHTTPServer
# ---------------------------------------------------------------------------


class Qwen38HTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying `ServerContext` with bounded concurrency and daemon threads."""

    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False
    request_queue_size = 64

    def __init__(self, server_address: tuple[str, int], ctx: ServerContext) -> None:
        self.ctx = ctx
        self._conn_sem = threading.BoundedSemaphore(ctx.max_connections)
        super().__init__(server_address, Qwen38RequestHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            try:
                request.settimeout(0.2)
                request.sendall(_OVERLOADED_503_BYTES)
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()


class Qwen38RequestHandler(BaseHTTPRequestHandler):
    """Hardened HTTP/1.0 handler implementing OpenAI `/v1` and Anthropic `/v1/messages`."""

    protocol_version = "HTTP/1.0"
    disable_nagle_algorithm = True

    def version_string(self) -> str:
        return "qwen38-tpu-engine"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    @property
    def ctx(self) -> ServerContext:
        return self.server.ctx  # type: ignore[attr-defined]

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(self.ctx.socket_timeout_s)
        self._reader = _DeadlineReader(self.connection, default_timeout_s=self.ctx.socket_timeout_s)
        # Close stdlib BufferedReader wrapper without closing the underlying socket, then replace rfile.
        try:
            self.rfile.close()
        except OSError:
            pass
        self.rfile = self._reader  # type: ignore[assignment]
        self._headers_sent: bool = False
        self._sse_format: str = "openai"

    def handle_one_request(self) -> None:
        """Enforce a strict total header-read deadline before parsing HTTP headers."""
        self._reader.set_deadline(time.monotonic() + self.ctx.header_timeout_s)
        try:
            self.raw_requestline = self._reader.readline(65537)
            if len(self.raw_requestline) > 65536:
                self.requestline = ""
                self.request_version = ""
                self.command = ""
                self._send_json(414, {"error": {"type": "invalid_request_error", "message": "Request-URI too long"}})
                return
            if not self.raw_requestline:
                self.close_connection = True
                return
            if not self.parse_request():
                return
        except TimeoutError:
            self._reader.set_deadline(None)
            try:
                self._send_json(408, {"error": {"type": "timeout_error", "message": "Request header read timed out"}})
            except _ClientGone:
                pass
            self.close_connection = True
            return
        except (BrokenPipeError, ConnectionResetError, OSError, _ClientGone):
            self.close_connection = True
            return
        finally:
            self._reader.set_deadline(None)

        method = getattr(self, f"do_{self.command}", self._method_not_allowed)
        method()
        try:
            self.wfile.flush()
        except OSError:
            pass

    def _raw(self, data: bytes | str) -> None:
        payload = data if isinstance(data, bytes) else data.encode("utf-8")
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError) as e:
            raise _ClientGone(str(e)) from None

    def _end_headers_safe(self) -> None:
        try:
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError) as e:
            raise _ClientGone(str(e)) from None
        self._headers_sent = True

    def _send_json(
        self,
        code: int,
        obj: Any,
        extra_headers: Sequence[tuple[str, str]] = (),
    ) -> None:
        body = _json_dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for k, v in extra_headers:
            self.send_header(k, v)
        self._end_headers_safe()
        self._raw(body)

    def _start_sse(self, fmt: str) -> None:
        self._sse_format = fmt
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._end_headers_safe()

    def _send_sse_error(self, err_type: str, message: str) -> None:
        try:
            if self._sse_format == "anthropic":
                self._raw(_format_sse({"type": "error", "error": {"type": err_type, "message": message}}, "error"))
            else:
                self._raw(_format_sse({"error": {"type": err_type, "message": message}}, "error"))
        except _ClientGone:
            pass

    def _check_auth(self) -> bool:
        return self.ctx.verify_api_key(
            self.headers.get("Authorization", ""),
            self.headers.get("x-api-key", ""),
        )

    def _normalized_path(self) -> str:
        raw_path = urlsplit(self.path).path
        return raw_path.rstrip("/") or "/"

    def _respond_error(
        self,
        status: int,
        err_type: str,
        message: str,
        headers: Sequence[tuple[str, str]] = (),
    ) -> None:
        if self._headers_sent:
            self._send_sse_error(err_type, message)
            return
        try:
            self._send_json(status, {"error": {"type": err_type, "message": message}}, headers)
        except _ClientGone:
            pass

    def _safe_dispatch(self, label: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except _ClientGone:
            self.ctx.log(f"client disconnected on {label}")
        except _HTTPError as e:
            self._respond_error(e.status, e.err_type, e.message, e.headers)
        except QueueFullError as e:
            self.ctx.inc_stat("rejected")
            self._respond_error(429, "rate_limit_error", str(e), [("Retry-After", "5")])
        except QueueTimeoutError as e:
            self._respond_error(503, "overloaded_error", str(e))
        except ValueError as e:
            self._respond_error(400, "invalid_request_error", str(e))
        except Exception:  # noqa: BLE001
            self.ctx.log("request failed:\n" + traceback.format_exc()[-1500:])
            self._respond_error(500, "api_error", "Internal server error")

    # ---- HTTP Method Dispatch ----

    def _method_not_allowed(self) -> None:
        def _run() -> None:
            self._send_json(
                405,
                {"error": {"type": "invalid_request_error", "message": f"Method {self.command} not allowed"}},
                [("Allow", "GET, POST")],
            )

        self._safe_dispatch(self.command, _run)

    def do_HEAD(self) -> None:
        """RFC 9110 §9.3.2: HEAD responses MUST NOT contain a message body."""

        def _run() -> None:
            self.send_response(405)
            self.send_header("Allow", "GET, POST")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self._end_headers_safe()

        self._safe_dispatch("HEAD", _run)

    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_OPTIONS = _method_not_allowed

    def do_GET(self) -> None:
        path = self._normalized_path()

        def _run() -> None:
            if path == "/health":
                self._send_json(200, self.ctx.health_payload())
                return
            if path == "/v1/models":
                if not self._check_auth():
                    self._send_json(401, {"error": {"type": "authentication_error", "message": "Invalid API key"}})
                    return
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": self.ctx.model_name,
                                "object": "model",
                                "created": self.ctx.created_ts,
                                "owned_by": "qwen38-tpu-engine",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"type": "not_found_error", "message": "Not found"}})

        self._safe_dispatch(path, _run)

    def do_POST(self) -> None:
        path = self._normalized_path()

        def _run() -> None:
            if not self._check_auth():
                self._send_json(401, {"error": {"type": "authentication_error", "message": "Invalid API key"}})
                return
            if path not in _POST_ROUTES:
                self._send_json(404, {"error": {"type": "not_found_error", "message": "Not found"}})
                return
            reader = _ChunkedBodyReader(
                self._reader, max_bytes=self.ctx.max_body_bytes, timeout_s=self.ctx.socket_timeout_s
            )
            body = reader.read_json(self.headers)
            if path == "/v1/messages/count_tokens":
                self._handle_count_tokens(body)
            elif path == "/v1/messages":
                self._handle_anthropic_messages(body)
            elif path == "/v1/chat/completions":
                self._handle_openai_chat(body)
            else:
                self._handle_openai_completions(body)

        self._safe_dispatch(path, _run)

    # ---- Shared Prompt Preparation ----

    def _prepare_chat_prompt(
        self,
        body: Mapping[str, Any],
        api: str,
    ) -> tuple[list[int], list[int], list[dict[str, Any]], str, str, bool, bool, int | None]:
        msgs, tools = anthropic_to_messages(body) if api == "anthropic" else openai_to_messages(body)
        choice, disable_parallel = tool_choice_of(body, api, tools)
        enable_thinking, effort, think_budget = resolve_thinking_controls(
            body,
            default_effort=self.ctx.renderer.reasoning_effort_default,
            default_budget=self.ctx.default_think_budget,
        )
        rendered_tools = None if choice == "none" else (tools or None)
        rendered = self.ctx.renderer.render(
            msgs,
            tools=rendered_tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=effort,
        )
        if len(rendered) > self.ctx.max_rendered_prompt_chars:
            raise _HTTPError(
                413,
                "payload_too_large",
                f"Rendered prompt size ({len(rendered)} chars) exceeds maximum allowed",
            )
        initial_mode = detect_initial_mode(rendered)
        forced_suffix, post_seed = build_forced_tool_suffix(choice, initial_mode)
        base_ids, full_ids = encode_prompt_with_suffix(self.ctx.tokenizer, rendered, forced_suffix)
        enable_tools = bool(tools) and choice != "none"
        stream_mode = "tool" if forced_suffix else initial_mode
        # Budget is armed ONLY when initial_mode == "thinking" AND no forced prefix closed </think>.
        effective_budget = think_budget if (initial_mode == "thinking" and not forced_suffix) else None
        return base_ids, full_ids, tools, stream_mode, post_seed, enable_tools, disable_parallel, effective_budget

    def _make_budget_tuple(self, think_budget: int | None) -> tuple[int, int, tuple[int, ...]] | None:
        if think_budget is None or self.ctx.think_end_id is None:
            return None
        return (int(think_budget), self.ctx.think_end_id, self.ctx.think_wrap_ids)

    # ---- Anthropic Endpoints ----

    def _handle_count_tokens(self, body: Mapping[str, Any]) -> None:
        base_ids, _, _, _, _, _, _, _ = self._prepare_chat_prompt(body, "anthropic")
        self._send_json(200, {"input_tokens": len(base_ids)})

    def _send_anthropic_json(self, rid: str, base_len: int, r: Mapping[str, Any]) -> None:
        cached = min(int(r["reused"]), base_len)
        uncached = base_len - cached
        content: list[dict[str, Any]] = []
        if r["reasoning"]:
            content.append({"type": "thinking", "thinking": r["reasoning"], "signature": ""})
        if r["text"].strip() or not r["calls"]:
            content.append({"type": "text", "text": r["text"]})
        for c in r["calls"]:
            content.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"]})
        self._send_json(
            200,
            {
                "id": rid,
                "type": "message",
                "role": "assistant",
                "model": self.ctx.model_name,
                "content": content,
                "stop_reason": _anthropic_stop_reason(r),
                "stop_sequence": r["stop_sequence"],
                "usage": {
                    "input_tokens": uncached,
                    "cache_read_input_tokens": cached,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": int(r["out_len"]),
                },
            },
        )

    def _handle_anthropic_messages(self, body: Mapping[str, Any]) -> None:
        base_ids, full_ids, tools, stream_mode, post_seed, enable_tools, disable_parallel, think_budget = (
            self._prepare_chat_prompt(body, "anthropic")
        )
        temperature, top_p, top_k, seed = _resolve_sampling_params(body, self.ctx)
        max_new = _resolve_max_new(body.get("max_tokens"), len(full_ids), self.ctx)
        stops = stops_of(body, key="stop_sequences")
        stream = _parse_bool_param(body.get("stream"), False, "stream")
        rid = f"msg_{uuid.uuid4().hex[:24]}"
        budget = self._make_budget_tuple(think_budget)

        self.ctx.inc_stat("requests")
        req, q = _submit_request(self.ctx, full_ids, max_new, temperature, top_p, top_k, seed, rid, budget)
        try:
            if not stream:
                r = _consume_generation(
                    self.ctx,
                    req,
                    q,
                    tools=tools,
                    stops=stops,
                    initial_mode=stream_mode,
                    enable_tools=enable_tools,
                    initial_tool_prefix=post_seed,
                    disable_parallel=disable_parallel,
                    id_prefix="toolu_",
                    is_disconnected=self._reader.is_peer_closed,
                )
                self._send_anthropic_json(rid, len(base_ids), r)
                return

            self._start_sse("anthropic")
            writer = _AnthropicSSEWriter(self._raw, rid=rid, model=self.ctx.model_name, base_len=len(base_ids))
            r = _consume_generation(
                self.ctx,
                req,
                q,
                tools=tools,
                stops=stops,
                initial_mode=stream_mode,
                enable_tools=enable_tools,
                initial_tool_prefix=post_seed,
                disable_parallel=disable_parallel,
                id_prefix="toolu_",
                on_event=writer.on_event,
                on_idle=writer.on_idle,
            )
            writer.finish(req, r)
        except BaseException:
            req.cancel()
            raise

    # ---- OpenAI Endpoints ----

    def _send_openai_chat_json(self, rid: str, created: int, base_len: int, r: Mapping[str, Any]) -> None:
        text_content = r["text"] if (r["text"].strip() or not r["calls"]) else None
        msg: dict[str, Any] = {"role": "assistant", "content": text_content}
        if r["reasoning"]:
            msg["reasoning_content"] = r["reasoning"]
        if r["calls"]:
            msg["tool_calls"] = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": _json_dumps(c["input"])},
                }
                for c in r["calls"]
            ]
        self._send_json(
            200,
            {
                "id": rid,
                "object": "chat.completion",
                "created": created,
                "model": self.ctx.model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": _openai_finish_reason(r)}],
                "usage": _openai_usage(base_len, r),
            },
        )

    def _handle_openai_chat(self, body: Mapping[str, Any]) -> None:
        _parse_required_int_param(body.get("n"), 1, "n", min_val=1, max_val=1)
        base_ids, full_ids, tools, stream_mode, post_seed, enable_tools, disable_parallel, think_budget = (
            self._prepare_chat_prompt(body, "openai")
        )
        temperature, top_p, top_k, seed = _resolve_sampling_params(body, self.ctx)
        raw_max = body.get("max_completion_tokens")
        if raw_max is None:
            raw_max = body.get("max_tokens")
        max_new = _resolve_max_new(raw_max, len(full_ids), self.ctx)
        stops = stops_of(body, key="stop")
        stream = _parse_bool_param(body.get("stream"), False, "stream")
        include_usage = _parse_include_usage(body)

        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        budget = self._make_budget_tuple(think_budget)

        self.ctx.inc_stat("requests")
        req, q = _submit_request(self.ctx, full_ids, max_new, temperature, top_p, top_k, seed, rid, budget)
        try:
            if not stream:
                r = _consume_generation(
                    self.ctx,
                    req,
                    q,
                    tools=tools,
                    stops=stops,
                    initial_mode=stream_mode,
                    enable_tools=enable_tools,
                    initial_tool_prefix=post_seed,
                    disable_parallel=disable_parallel,
                    id_prefix="call_",
                    is_disconnected=self._reader.is_peer_closed,
                )
                self._send_openai_chat_json(rid, created, len(base_ids), r)
                return

            self._start_sse("openai")
            writer = _OpenAIChatSSEWriter(
                self._raw,
                rid=rid,
                created=created,
                model=self.ctx.model_name,
                base_len=len(base_ids),
                include_usage=include_usage,
            )
            r = _consume_generation(
                self.ctx,
                req,
                q,
                tools=tools,
                stops=stops,
                initial_mode=stream_mode,
                enable_tools=enable_tools,
                initial_tool_prefix=post_seed,
                disable_parallel=disable_parallel,
                id_prefix="call_",
                on_event=writer.on_event,
                on_idle=writer.on_idle,
            )
            writer.finish(r)
        except BaseException:
            req.cancel()
            raise

    def _handle_openai_completions(self, body: Mapping[str, Any]) -> None:
        _parse_required_int_param(body.get("n"), 1, "n", min_val=1, max_val=1)
        ids, prompt_str = _parse_completions_prompt(body.get("prompt"), self.ctx)
        temperature, top_p, top_k, seed = _resolve_sampling_params(body, self.ctx)
        max_new = _resolve_max_new(body.get("max_tokens"), len(ids), self.ctx)
        stops = stops_of(body, key="stop")
        stream = _parse_bool_param(body.get("stream"), False, "stream")
        echo = _parse_bool_param(body.get("echo"), False, "echo")
        include_usage = _parse_include_usage(body)
        rid = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        self.ctx.inc_stat("requests")
        req, q = _submit_request(self.ctx, ids, max_new, temperature, top_p, top_k, seed, rid, None)
        try:
            if not stream:
                r = _consume_generation(
                    self.ctx,
                    req,
                    q,
                    tools=None,
                    stops=stops,
                    initial_mode="text",
                    enable_tools=False,
                    initial_tool_prefix="",
                    disable_parallel=False,
                    id_prefix="call_",
                    is_disconnected=self._reader.is_peer_closed,
                )
                text_out = (prompt_str + r["text"]) if echo else r["text"]
                self._send_json(
                    200,
                    {
                        "id": rid,
                        "object": "text_completion",
                        "created": created,
                        "model": self.ctx.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "text": text_out,
                                "finish_reason": "length" if r["stop"] == "length" else "stop",
                            }
                        ],
                        "usage": _openai_usage(len(ids), r),
                    },
                )
                return

            self._start_sse("openai")
            if echo and prompt_str:
                self._raw(
                    _format_sse(
                        {
                            "id": rid,
                            "object": "text_completion",
                            "created": created,
                            "model": self.ctx.model_name,
                            "choices": [{"index": 0, "text": prompt_str, "finish_reason": None}],
                        }
                    )
                )

            def _on_event(_kind: str, val: Any, _req_obj: Request) -> None:
                self._raw(
                    _format_sse(
                        {
                            "id": rid,
                            "object": "text_completion",
                            "created": created,
                            "model": self.ctx.model_name,
                            "choices": [{"index": 0, "text": val, "finish_reason": None}],
                        }
                    )
                )

            r = _consume_generation(
                self.ctx,
                req,
                q,
                tools=None,
                stops=stops,
                initial_mode="text",
                enable_tools=False,
                initial_tool_prefix="",
                disable_parallel=False,
                id_prefix="call_",
                on_event=_on_event,
                on_idle=lambda _r: self._raw(b": keep-alive\n\n"),
            )
            parts = [
                _format_sse(
                    {
                        "id": rid,
                        "object": "text_completion",
                        "created": created,
                        "model": self.ctx.model_name,
                        "choices": [{"index": 0, "text": "", "finish_reason": "length" if r["stop"] == "length" else "stop"}],
                    }
                )
            ]
            if include_usage:
                parts.append(
                    _format_sse(
                        {
                            "id": rid,
                            "object": "text_completion",
                            "created": created,
                            "model": self.ctx.model_name,
                            "choices": [],
                            "usage": _openai_usage(len(ids), r),
                        }
                    )
                )
            parts.append("data: [DONE]\n\n")
            self._raw("".join(parts))
        except BaseException:
            req.cancel()
            raise


def create_server(
    ctx: ServerContext,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    allow_unauthenticated: bool = False,
) -> Qwen38HTTPServer:
    """Create a hardened `Qwen38HTTPServer` bound to `127.0.0.1:port` by default."""
    if not ctx.api_key and host not in _LOOPBACK_HOSTS and not allow_unauthenticated:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r} without api_key "
            "(pass allow_unauthenticated=True to override)"
        )
    return Qwen38HTTPServer((host, int(port)), ctx)


__all__ = [
    "DEFAULT_HEADER_TIMEOUT_S",
    "DEFAULT_KEEPALIVE_S",
    "DEFAULT_MAX_CONNECTIONS",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_SOCKET_TIMEOUT_S",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TOP_K",
    "DEFAULT_TOP_P",
    "MAX_BODY_BYTES",
    "MAX_TEMPERATURE",
    "Qwen38HTTPServer",
    "Qwen38RequestHandler",
    "ServerContext",
    "create_server",
]
