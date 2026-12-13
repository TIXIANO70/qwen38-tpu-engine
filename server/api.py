"""Hardened stdlib-only HTTP/SSE server for OpenAI (`/v1`) and Anthropic (`/v1/messages`).

Designed for Kaggle TPU v5e-8 behind Cloudflare Tunnel (Spec §5.3):
- Binds `127.0.0.1` by default, `HTTP/1.0` (one request per connection, clean SSE framing),
  `daemon_threads = True`, `allow_reuse_address = True`, `disable_nagle_algorithm = True`.
- Enforces `Content-Length` bounds (`0 <= n <= 16 MiB`), full incremental `Transfer-Encoding: chunked`
  decoding, CWE-444 anti-smuggling guards, total body-read deadline (Slowloris -> 408),
  and per-write SSE timeouts (`30 s`) calling `req.cancel()` on disconnect.
- Authenticates via constant-time `hmac.compare_digest` over UTF-8 bytes (`Authorization: Bearer`
  or `x-api-key`) on all endpoints except public `GET /health`.
- Submits requests to `Scheduler` BEFORE sending `200 OK` SSE headers so `429 QueueFullError`
  (`Retry-After: 5`) and `400 ValueError` return proper HTTP status codes even on `stream: true`.
- Reports Anthropic `input_tokens` (uncached) + `cache_read_input_tokens` (reused) without
  double-counting for Claude Code, emits lazy `message_start` + `signature_delta` + 15s pings,
  and supports OpenAI `stream_options.include_usage` + `prompt_tokens_details.cached_tokens`.
"""

from __future__ import annotations

import hmac
import json
import math
import queue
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
MAX_BODY_BYTES: int = 16 * 1024 * 1024  # 16 MiB
_MAX_CHUNK_LINE_BYTES: int = 4096
_MAX_TRAILER_LINES: int = 64
_INT32_MAX: int = (1 << 31) - 1
_IDLE_SENTINEL = object()
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

_THINK_WRAP_TEXT = "\n\nMy thinking budget is used up, so I will give the answer directly now.\n"


class _ClientGone(Exception):
    """Raised when the remote client closes or times out during response/SSE writes."""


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
        max_body_bytes: int = MAX_BODY_BYTES,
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
        self.max_body_bytes = max(1, int(max_body_bytes))
        self.log = log
        self.created_ts = int(time.time())

        self._stats_lock = threading.Lock()
        self.stats: dict[str, int] = {"requests": 0, "rejected": 0}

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
        return int(self.scheduler.eng.cfg.max_len)

    @property
    def vocab_size(self) -> int:
        return int(self.scheduler.eng.cfg.vocab_size)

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


# ---------------------------------------------------------------------------
# Strict Request Parameter Helpers
# ---------------------------------------------------------------------------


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


def _parse_int_param(
    raw: Any,
    default: int | None,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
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
    temperature = _parse_float_param(req.get("temperature"), ctx.default_temperature, "temperature", min_val=0.0)
    top_p = _parse_float_param(req.get("top_p"), ctx.default_top_p, "top_p", min_val=0.0, max_val=1.0)
    top_k = _parse_int_param(req.get("top_k"), ctx.default_top_k, "top_k", min_val=0, max_val=_INT32_MAX)
    assert top_k is not None
    seed_raw = _parse_int_param(req.get("seed"), None, "seed")
    seed = None if seed_raw is None else (seed_raw & 0xFFFFFFFF)
    return temperature, top_p, top_k, seed


def _resolve_max_new(raw_max: Any, prompt_len: int, ctx: ServerContext) -> int:
    avail = ctx.max_len - prompt_len - 1
    if avail <= 0:
        raise ValueError(f"Prompt length {prompt_len} leaves no room for generation (max_len={ctx.max_len})")
    if raw_max is None:
        return min(ctx.default_max_tokens, avail)
    req_max = _parse_int_param(raw_max, None, "max_tokens")
    assert req_max is not None
    if req_max <= 0:
        raise ValueError(f"max_tokens must be > 0, got {req_max}")
    return min(req_max, avail)


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, allow_nan=False, ensure_ascii=False)


def _finite_or_none(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, 3)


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
) -> dict[str, Any]:
    """Consume tokens from `q`, running `TokenStream` + `StopFilter` and flushing on completion."""
    ts = TokenStream(
        ctx.tokenizer,
        stop_ids=ctx.stop_ids,
        tools=tools,
        initial_mode=initial_mode,
        enable_tools=enable_tools,
        initial_tool_prefix=initial_tool_prefix,
        id_prefix=id_prefix,
    )
    sf = StopFilter(stops)
    res: dict[str, Any] = {"reasoning": "", "text": "", "calls": [], "out_len": 0}
    stopped_by_seq = False
    stopped_by_parallel = False
    last_activity = time.monotonic()
    keepalive = ctx.keepalive_s if ctx.keepalive_s > 0.0 else None

    def _emit(kind: str, val: Any) -> None:
        nonlocal last_activity
        last_activity = time.monotonic()
        if kind == "thinking":
            res["reasoning"] += val
        elif kind == "text":
            res["text"] += val
        else:
            res["calls"].append(val)
        if on_event is not None:
            on_event(kind, val, req)

    def _route_events(events: list[tuple[str, Any]]) -> bool:
        nonlocal stopped_by_seq, stopped_by_parallel
        for kind, val in events:
            if kind == "text":
                out, hit = sf.feed(val)
                if out:
                    _emit("text", out)
                if hit is not None:
                    stopped_by_seq = True
                    return True
            else:
                held = sf.flush()
                if held:
                    _emit("text", held)
                _emit(kind, val)
                if kind == "tool" and disable_parallel:
                    stopped_by_parallel = True
                    return True
        return False

    try:
        while True:
            try:
                item = q.get(timeout=keepalive)
            except queue.Empty:
                item = _IDLE_SENTINEL

            if item is None:
                break
            if item is _IDLE_SENTINEL:
                if on_idle is not None and (keepalive is None or (time.monotonic() - last_activity) >= keepalive):
                    last_activity = time.monotonic()
                    on_idle(req)
                continue
            if stopped_by_seq or stopped_by_parallel:
                continue

            res["out_len"] += 1
            if _route_events(ts.feed(int(item))):
                req.cancel()
                continue
            if on_idle is not None and keepalive is not None and (time.monotonic() - last_activity) >= keepalive:
                last_activity = time.monotonic()
                on_idle(req)
    except Exception:
        req.cancel()
        raise

    req.done.wait(timeout=5.0)
    if req.error is not None:
        raise req.error

    reason = "stop_sequence" if stopped_by_seq else ("stop" if stopped_by_parallel else (req.stop_reason or "stop"))
    if not stopped_by_seq and not stopped_by_parallel and reason != "cancelled":
        # CRITICAL (P0-5): Drain TokenStream.flush() BEFORE StopFilter.flush() so held UTF-8 bytes
        # and truncated <tool_call> blocks are emitted cleanly on max_tokens ("length").
        if _route_events(ts.flush()):
            reason = "stop_sequence"
        if not stopped_by_seq:
            held = sf.flush()
            if held:
                _emit("text", held)

    res["stop"] = reason
    res["stop_sequence"] = sf.hit
    res["truncated_tool_call"] = ts.truncated_tool_call
    res["reused"] = int(req.reused)
    res["prefill_s"] = float(req.prefill_s)
    res["decode_s"] = float(req.decode_s)
    return res


# ---------------------------------------------------------------------------
# Hardened Stdlib HTTP Handler & ThreadingHTTPServer
# ---------------------------------------------------------------------------


class Qwen38HTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying `ServerContext` with daemon threads and address reuse."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], ctx: ServerContext) -> None:
        self.ctx = ctx
        super().__init__(server_address, Qwen38RequestHandler)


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
        self._headers_sent: bool = False
        self._sse_format: str = "openai"

    def _raw(self, data: bytes | str) -> None:
        payload = data if isinstance(data, bytes) else data.encode("utf-8")
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError) as e:
            raise _ClientGone(str(e)) from None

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
        self.end_headers()
        self._headers_sent = True
        self._raw(body)

    def _start_sse(self, fmt: str) -> None:
        self._sse_format = fmt
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self._headers_sent = True

    def _send_sse(self, obj: Any, event: str | None = None) -> None:
        prefix = f"event: {event}\n" if event else ""
        self._raw(f"{prefix}data: {_json_dumps(obj)}\n\n")

    def _send_sse_error(self, err_type: str, message: str) -> None:
        try:
            if self._sse_format == "anthropic":
                self._send_sse({"type": "error", "error": {"type": err_type, "message": message}}, "error")
            else:
                self._send_sse({"error": {"type": err_type, "message": message}}, "error")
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

    # ---- Hardened Body Reading (Content-Length + Incremental Chunked + Slowloris Deadline) ----

    def _set_remaining_timeout(self, deadline: float) -> None:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise _HTTPError(408, "timeout_error", "Request body read timed out")
        self.connection.settimeout(rem)

    def _read_exact(self, n: int, deadline: float) -> bytes:
        chunks: list[bytes] = []
        remaining = n
        while remaining > 0:
            self._set_remaining_timeout(deadline)
            try:
                part = self.rfile.read(min(remaining, 65536))
            except TimeoutError as e:
                raise _HTTPError(408, "timeout_error", "Request body read timed out") from e
            if not part:
                raise _HTTPError(400, "invalid_request_error", "Unexpected EOF while reading request body")
            chunks.append(part)
            remaining -= len(part)
        return b"".join(chunks)

    def _readline_bounded(self, max_len: int, deadline: float) -> bytes:
        self._set_remaining_timeout(deadline)
        try:
            line = self.rfile.readline(max_len + 1)
        except TimeoutError as e:
            raise _HTTPError(408, "timeout_error", "Request body read timed out") from e
        if not line:
            raise _HTTPError(400, "invalid_request_error", "Unexpected EOF in chunked body")
        if len(line) > max_len or not line.endswith(b"\n"):
            raise _HTTPError(400, "invalid_request_error", "Malformed or overly long chunk header line")
        return line

    def _read_chunked_body(self, deadline: float) -> bytes:
        out = bytearray()
        max_bytes = self.ctx.max_body_bytes
        while True:
            raw_line = self._readline_bounded(_MAX_CHUNK_LINE_BYTES, deadline)
            if not raw_line.endswith(b"\r\n"):
                raise _HTTPError(400, "invalid_request_error", "Chunk size line missing CRLF")
            size_token = raw_line[:-2].split(b";", 1)[0].strip()
            try:
                hex_str = size_token.decode("ascii")
            except UnicodeDecodeError as e:
                raise _HTTPError(400, "invalid_request_error", "Non-ASCII chunk size") from e
            if not (1 <= len(hex_str) <= 8) or not all(c in _HEX_CHARS for c in hex_str):
                raise _HTTPError(400, "invalid_request_error", f"Invalid chunk size: {hex_str!r}")
            chunk_size = int(hex_str, 16)

            if chunk_size == 0:
                for _ in range(_MAX_TRAILER_LINES + 1):
                    trailer = self._readline_bounded(_MAX_CHUNK_LINE_BYTES, deadline)
                    if trailer == b"\r\n":
                        return bytes(out)
                raise _HTTPError(400, "invalid_request_error", "Too many chunked trailer lines")

            if len(out) + chunk_size > max_bytes:
                raise _HTTPError(
                    413,
                    "payload_too_large",
                    f"Request body exceeds limit of {max_bytes} bytes",
                )
            out.extend(self._read_exact(chunk_size, deadline))
            crlf = self._read_exact(2, deadline)
            if crlf != b"\r\n":
                raise _HTTPError(400, "invalid_request_error", "Chunk data missing trailing CRLF")

    def _read_json_body(self) -> dict[str, Any]:
        te_headers = self.headers.get_all("Transfer-Encoding") or []
        cl_headers = self.headers.get_all("Content-Length") or []
        if te_headers and cl_headers:
            raise _HTTPError(400, "invalid_request_error", "Both Transfer-Encoding and Content-Length present")
        if len(cl_headers) > 1:
            raise _HTTPError(400, "invalid_request_error", "Multiple Content-Length headers are not allowed")

        deadline = time.monotonic() + self.ctx.socket_timeout_s
        try:
            if te_headers:
                encodings = [tok.strip().lower() for h in te_headers for tok in h.split(",") if tok.strip()]
                if encodings != ["chunked"]:
                    raise _HTTPError(400, "invalid_request_error", f"Unsupported Transfer-Encoding: {encodings!r}")
                raw = self._read_chunked_body(deadline)
            elif cl_headers:
                cl_str = cl_headers[0].strip()
                if not cl_str or not cl_str.isascii() or not cl_str.isdigit():
                    raise _HTTPError(400, "invalid_request_error", f"Invalid Content-Length: {cl_str!r}")
                n = int(cl_str)
                if n > self.ctx.max_body_bytes:
                    raise _HTTPError(
                        413,
                        "payload_too_large",
                        f"Content-Length {n} exceeds limit of {self.ctx.max_body_bytes} bytes",
                    )
                raw = self._read_exact(n, deadline) if n > 0 else b""
            else:
                raw = b""
        finally:
            self.connection.settimeout(self.ctx.socket_timeout_s)

        if not raw:
            return {}
        try:
            text = raw.decode("utf-8")
            parsed = strict_json_loads(text)
        except (UnicodeDecodeError, ValueError) as e:
            raise _HTTPError(400, "invalid_request_error", f"Invalid JSON body: {e}") from e
        if not isinstance(parsed, dict):
            raise _HTTPError(400, "invalid_request_error", "JSON request body must be an object")
        return parsed

    # ---- HTTP Method Dispatch ----

    def _method_not_allowed(self) -> None:
        self._send_json(
            405,
            {"error": {"type": "invalid_request_error", "message": f"Method {self.command} not allowed"}},
            [("Allow", "GET, POST")],
        )

    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_HEAD = _method_not_allowed
    do_OPTIONS = _method_not_allowed

    def do_GET(self) -> None:
        path = self._normalized_path()
        if path == "/health":
            self._handle_health()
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

    def _handle_health(self) -> None:
        sched = self.ctx.scheduler
        cfg = sched.eng.cfg
        d0 = sched.eng.mesh.devices.flat[0]
        sched_state = {k: v for k, v in sched.state.items() if not isinstance(v, float) or math.isfinite(v)}
        payload = {
            "status": "ok",
            "model": self.ctx.model_name,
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
            "hbm_free_gb": _finite_or_none(sched.free_gb()),
            "hbm_free_in_use_gb": _finite_or_none(in_use_free_gb(d0)),
            **sched_state,
            **self.ctx.snapshot_stats(),
        }
        self._send_json(200, payload)

    def do_POST(self) -> None:
        if not self._check_auth():
            self._send_json(401, {"error": {"type": "authentication_error", "message": "Invalid API key"}})
            return
        path = self._normalized_path()
        try:
            body = self._read_json_body()
            if path == "/v1/messages/count_tokens":
                self._handle_count_tokens(body)
            elif path == "/v1/messages":
                self._handle_anthropic_messages(body)
            elif path == "/v1/chat/completions":
                self._handle_openai_chat(body)
            elif path == "/v1/completions":
                self._handle_openai_completions(body)
            else:
                self._send_json(404, {"error": {"type": "not_found_error", "message": "Not found"}})
        except _ClientGone:
            self.ctx.log(f"client disconnected on {path}")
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

    def _handle_anthropic_messages(self, body: Mapping[str, Any]) -> None:
        base_ids, full_ids, tools, stream_mode, post_seed, enable_tools, disable_parallel, think_budget = (
            self._prepare_chat_prompt(body, "anthropic")
        )
        temperature, top_p, top_k, seed = _resolve_sampling_params(body, self.ctx)
        max_new = _resolve_max_new(body.get("max_tokens"), len(full_ids), self.ctx)
        stops = stops_of(body, key="stop_sequences")
        stream = bool(body.get("stream", False))
        rid = f"msg_{uuid.uuid4().hex[:24]}"
        budget = self._make_budget_tuple(think_budget)

        self.ctx.inc_stat("requests")
        req, q = _submit_request(self.ctx, full_ids, max_new, temperature, top_p, top_k, seed, rid, budget)

        def _stop_reason(r: Mapping[str, Any]) -> str:
            if r["calls"] and not r["truncated_tool_call"]:
                return "tool_use"
            if r["stop"] == "length":
                return "max_tokens"
            if r["stop"] == "stop_sequence":
                return "stop_sequence"
            return "end_turn"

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
            )
            cached = min(r["reused"], len(base_ids))
            uncached = len(base_ids) - cached
            content: list[dict[str, Any]] = []
            if r["reasoning"]:
                content.append({"type": "thinking", "thinking": r["reasoning"], "signature": ""})
            if r["text"] or not r["calls"]:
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
                    "stop_reason": _stop_reason(r),
                    "stop_sequence": r["stop_sequence"],
                    "usage": {
                        "input_tokens": uncached,
                        "cache_read_input_tokens": cached,
                        "cache_creation_input_tokens": 0,
                        "output_tokens": r["out_len"],
                    },
                },
            )
            return

        self._start_sse("anthropic")
        st: dict[str, Any] = {"started": False, "idx": -1, "open": None}

        def _ensure_message_start(req_obj: Request) -> None:
            if st["started"]:
                return
            st["started"] = True
            cached = min(int(req_obj.reused), len(base_ids))
            uncached = len(base_ids) - cached
            self._send_sse(
                {
                    "type": "message_start",
                    "message": {
                        "id": rid,
                        "type": "message",
                        "role": "assistant",
                        "model": self.ctx.model_name,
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

        def _close_block() -> None:
            kind = st["open"]
            if kind is None:
                return
            if kind == "thinking":
                self._send_sse(
                    {
                        "type": "content_block_delta",
                        "index": st["idx"],
                        "delta": {"type": "signature_delta", "signature": ""},
                    },
                    "content_block_delta",
                )
            self._send_sse({"type": "content_block_stop", "index": st["idx"]}, "content_block_stop")
            st["open"] = None

        def _open_block(kind: str) -> None:
            st["idx"] += 1
            st["open"] = kind
            blk = {"type": "thinking", "thinking": ""} if kind == "thinking" else {"type": "text", "text": ""}
            self._send_sse(
                {"type": "content_block_start", "index": st["idx"], "content_block": blk},
                "content_block_start",
            )

        def _on_idle(_req_obj: Request) -> None:
            if st["started"]:
                self._send_sse({"type": "ping"}, "ping")
            else:
                # Valid SSE comment while queued/prefilling before `req.reused` is known.
                self._raw(b": keep-alive\n\n")

        def _on_event(kind: str, val: Any, req_obj: Request) -> None:
            _ensure_message_start(req_obj)
            if kind in ("thinking", "text"):
                if st["open"] != kind:
                    _close_block()
                    _open_block(kind)
                delta = (
                    {"type": "thinking_delta", "thinking": val}
                    if kind == "thinking"
                    else {"type": "text_delta", "text": val}
                )
                self._send_sse(
                    {"type": "content_block_delta", "index": st["idx"], "delta": delta},
                    "content_block_delta",
                )
            else:
                _close_block()
                st["idx"] += 1
                self._send_sse(
                    {
                        "type": "content_block_start",
                        "index": st["idx"],
                        "content_block": {"type": "tool_use", "id": val["id"], "name": val["name"], "input": {}},
                    },
                    "content_block_start",
                )
                self._send_sse(
                    {
                        "type": "content_block_delta",
                        "index": st["idx"],
                        "delta": {"type": "input_json_delta", "partial_json": _json_dumps(val["input"])},
                    },
                    "content_block_delta",
                )
                self._send_sse({"type": "content_block_stop", "index": st["idx"]}, "content_block_stop")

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
            on_event=_on_event,
            on_idle=_on_idle,
        )
        _ensure_message_start(req)
        _close_block()
        cached = min(r["reused"], len(base_ids))
        uncached = len(base_ids) - cached
        self._send_sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": _stop_reason(r), "stop_sequence": r["stop_sequence"]},
                "usage": {
                    "input_tokens": uncached,
                    "cache_read_input_tokens": cached,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": r["out_len"],
                },
            },
            "message_delta",
        )
        self._send_sse({"type": "message_stop"}, "message_stop")

    # ---- OpenAI Endpoints ----

    def _handle_openai_chat(self, body: Mapping[str, Any]) -> None:
        n_val = _parse_int_param(body.get("n"), 1, "n", min_val=1, max_val=1)
        assert n_val == 1
        base_ids, full_ids, tools, stream_mode, post_seed, enable_tools, disable_parallel, think_budget = (
            self._prepare_chat_prompt(body, "openai")
        )
        temperature, top_p, top_k, seed = _resolve_sampling_params(body, self.ctx)
        raw_max = body.get("max_completion_tokens")
        if raw_max is None:
            raw_max = body.get("max_tokens")
        max_new = _resolve_max_new(raw_max, len(full_ids), self.ctx)
        stops = stops_of(body, key="stop")
        stream = bool(body.get("stream", False))
        stream_opts = body.get("stream_options") or {}
        if not isinstance(stream_opts, Mapping):
            raise ValueError("stream_options must be an object")
        include_usage = bool(stream_opts.get("include_usage", False))

        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        budget = self._make_budget_tuple(think_budget)

        self.ctx.inc_stat("requests")
        req, q = _submit_request(self.ctx, full_ids, max_new, temperature, top_p, top_k, seed, rid, budget)

        def _finish_reason(r: Mapping[str, Any]) -> str:
            if r["calls"] and not r["truncated_tool_call"]:
                return "tool_calls"
            return "length" if r["stop"] == "length" else "stop"

        def _usage(r: Mapping[str, Any]) -> dict[str, Any]:
            cached = min(r["reused"], len(base_ids))
            return {
                "prompt_tokens": len(base_ids),
                "completion_tokens": r["out_len"],
                "total_tokens": len(base_ids) + r["out_len"],
                "prompt_tokens_details": {"cached_tokens": cached},
            }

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
            )
            msg: dict[str, Any] = {"role": "assistant", "content": r["text"] if (r["text"] or not r["calls"]) else None}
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
                    "choices": [{"index": 0, "message": msg, "finish_reason": _finish_reason(r)}],
                    "usage": _usage(r),
                },
            )
            return

        self._start_sse("openai")
        st = {"role_sent": False, "tool_idx": 0}

        def _send_chunk(delta: dict[str, Any], finish: str | None = None) -> None:
            self._send_sse(
                {
                    "id": rid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.ctx.model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
            )

        def _ensure_role() -> None:
            if not st["role_sent"]:
                st["role_sent"] = True
                _send_chunk({"role": "assistant"})

        def _on_idle(_req_obj: Request) -> None:
            self._raw(b": keep-alive\n\n")

        def _on_event(kind: str, val: Any, _req_obj: Request) -> None:
            _ensure_role()
            if kind == "thinking":
                _send_chunk({"reasoning_content": val})
            elif kind == "text":
                _send_chunk({"content": val})
            else:
                idx = st["tool_idx"]
                st["tool_idx"] = idx + 1
                _send_chunk(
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
            on_event=_on_event,
            on_idle=_on_idle,
        )
        _ensure_role()
        _send_chunk({}, _finish_reason(r))
        if include_usage:
            self._send_sse(
                {
                    "id": rid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": self.ctx.model_name,
                    "choices": [],
                    "usage": _usage(r),
                }
            )
        self._raw(b"data: [DONE]\n\n")

    def _handle_openai_completions(self, body: Mapping[str, Any]) -> None:
        n_val = _parse_int_param(body.get("n"), 1, "n", min_val=1, max_val=1)
        assert n_val == 1
        prompt_text = body.get("prompt")
        if not isinstance(prompt_text, str) or not prompt_text:
            raise ValueError("'prompt' must be a non-empty string")
        ids = self.ctx.tokenizer.encode_ids(prompt_text)
        if not ids:
            raise ValueError("'prompt' encoded to zero tokens")
        temperature, top_p, top_k, seed = _resolve_sampling_params(body, self.ctx)
        max_new = _resolve_max_new(body.get("max_tokens"), len(ids), self.ctx)
        stops = stops_of(body, key="stop")
        stream = bool(body.get("stream", False))
        rid = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        self.ctx.inc_stat("requests")
        req, q = _submit_request(self.ctx, ids, max_new, temperature, top_p, top_k, seed, rid, None)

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
            )
            cached = min(r["reused"], len(ids))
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
                            "text": r["text"],
                            "finish_reason": "length" if r["stop"] == "length" else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(ids),
                        "completion_tokens": r["out_len"],
                        "total_tokens": len(ids) + r["out_len"],
                        "prompt_tokens_details": {"cached_tokens": cached},
                    },
                },
            )
            return

        self._start_sse("openai")

        def _on_event(_kind: str, val: Any, _req_obj: Request) -> None:
            self._send_sse(
                {
                    "id": rid,
                    "object": "text_completion",
                    "created": created,
                    "model": self.ctx.model_name,
                    "choices": [{"index": 0, "text": val, "finish_reason": None}],
                }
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
        self._send_sse(
            {
                "id": rid,
                "object": "text_completion",
                "created": created,
                "model": self.ctx.model_name,
                "choices": [{"index": 0, "text": "", "finish_reason": "length" if r["stop"] == "length" else "stop"}],
            }
        )
        self._raw(b"data: [DONE]\n\n")


def create_server(
    ctx: ServerContext,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> Qwen38HTTPServer:
    """Create a hardened `Qwen38HTTPServer` bound to `127.0.0.1:port` by default."""
    return Qwen38HTTPServer((host, int(port)), ctx)


__all__ = [
    "DEFAULT_KEEPALIVE_S",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_SOCKET_TIMEOUT_S",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TOP_K",
    "DEFAULT_TOP_P",
    "MAX_BODY_BYTES",
    "Qwen38HTTPServer",
    "Qwen38RequestHandler",
    "ServerContext",
    "create_server",
]
