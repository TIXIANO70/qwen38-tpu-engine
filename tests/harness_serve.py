#!/usr/bin/env python3
"""End-to-end CPU TP=8 smoke harness for qwen38-tpu-engine (Spec §5.4, target < 60 s).

Runs the full production stack locally with zero mocks:
  W8A16 (min_size=0) + KV int8 + pallas_gdn(interpret=True) + 2D Mesh(4, 2)
  + AOTDiskCache + MtpPolicy + SnapStore + Scheduler + hardened HTTP/SSE server.

Run directly:
    XLA_FLAGS=--xla_force_host_platform_device_count=8 uv run python tests/harness_serve.py
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import tempfile
import threading
import time
from typing import Any

# Set 8 virtual host devices before importing JAX when invoked directly as a script.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import jax  # noqa: E402
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers  # noqa: E402

import engine.aot as aot  # noqa: E402
from engine.config import Cfg  # noqa: E402
from engine.engine import Qwen38Engine, make_mesh  # noqa: E402
from engine.scheduler import MtpPolicy, Scheduler, make_system_end_fn  # noqa: E402
from engine.weights import init_random_params  # noqa: E402
from server.api import ServerContext, create_server  # noqa: E402
from server.parsers import ChatTemplateRenderer, TokenizerAdapter  # noqa: E402

HARNESS_TEMPLATE = r"""{%- set effort = reasoning_effort|default('xhigh') -%}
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


def build_harness_tokenizer(vocab_size: int = 512) -> TokenizerAdapter:
    """Build a pure-`tokenizers` ByteLevel BPE tokenizer covering all 512 IDs with non-empty decodes."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab: dict[str, int] = {ch: i for i, ch in enumerate(alphabet)}
    nl_ch = pre_tokenizers.ByteLevel(add_prefix_space=False).pre_tokenize_str("\n")[0][0]
    vocab[nl_ch + nl_ch] = len(vocab)
    merges = [(nl_ch, nl_ch)]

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
    tok.add_tokens(
        [
            AddedToken("<think>", special=False),
            AddedToken("</think>", special=False),
            AddedToken("<tool_call>", special=False),
            AddedToken("</tool_call>", special=False),
        ]
    )
    remaining = vocab_size - tok.get_vocab_size()
    if remaining > 0:
        tok.add_tokens([AddedToken(f"w{i:03d} ", special=False) for i in range(remaining)])
    assert tok.get_vocab_size() == vocab_size, f"Expected vocab {vocab_size}, got {tok.get_vocab_size()}"
    return TokenizerAdapter(tok)


def build_harness_cfg() -> Cfg:
    """Exact Spec §5.4 multi-Q / multi-group mini-model geometry (`W8A16` + KV `int8` + `pallas`)."""
    return Cfg(
        hidden_size=128,
        intermediate_size=256,
        vocab_size=512,
        num_hidden_layers=4,
        full_attention_interval=4,
        max_position_embeddings=256,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=16,
        partial_rotary_factor=0.25,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        num_nextn_predict_layers=1,
        max_len=256,
        kv_block=64,
        snap_chunk=64,
        kv_dtype="int8",
        weight_dtype="w8a16",
        quant_min_size=0,
        gdn_backend="pallas",
    )


def _http_post(
    port: int, path: str, body: dict[str, Any], headers: dict[str, str], *, timeout: float = 30.0
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, body=json.dumps(body).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _http_get(port: int, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15.0)
    try:
        conn.request("GET", path, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _raw_chunked_post(port: int, path: str, api_key: str, payload: bytes) -> tuple[int, bytes]:
    half = len(payload) // 2
    chunked = (
        f"{half:x};ext=1\r\n".encode("ascii")
        + payload[:half]
        + b"\r\n"
        + f"{len(payload) - half:x}\r\n".encode("ascii")
        + payload[half:]
        + b"\r\n0\r\n\r\n"
    )
    req = (
        f"POST {path} HTTP/1.1\r\nHost: localhost\r\nx-api-key: {api_key}\r\n"
        "Transfer-Encoding: chunked\r\n\r\n"
    ).encode("ascii") + chunked
    with socket.create_connection(("127.0.0.1", port), timeout=15.0) as s:
        s.sendall(req)
        parts: list[bytes] = []
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            parts.append(chunk)
    raw = b"".join(parts)
    head, _, body = raw.partition(b"\r\n\r\n")
    status = int(head.split(b"\r\n", 1)[0].split()[1])
    return status, body


def _parse_sse(raw: bytes) -> list[tuple[str | None, str]]:
    out: list[tuple[str | None, str]] = []
    cur_ev: str | None = None
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("event:"):
            cur_ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            out.append((cur_ev, line.split(":", 1)[1].strip()))
            cur_ev = None
    return out


def _wait_idle(sched: Scheduler, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if len(sched.active) == 0 and len(sched.pending) == 0:
            return
        time.sleep(0.05)
    raise AssertionError(
        f"Expected scheduler idle (active=0, pending=0), got active={len(sched.active)} pending={len(sched.pending)}"
    )


def _step_health_and_count_tokens(port: int, api_key: str) -> None:
    code, _, body = _http_get(port, "/health")
    assert code == 200
    health = json.loads(body)
    assert health["status"] == "ok" and health["hbm_free_gb"] is None and health["layers"] == 4
    assert _http_get(port, "/v1/models")[0] == 401
    assert _http_get(port, "/v1/models", {"Authorization": f"Bearer {api_key}"})[0] == 200

    # Include Anthropic `tools` so `tool | tojson(indent=2)` executes through Jinja2 sandbox end-to-end.
    ct_payload = json.dumps(
        {
            "system": "x-anthropic-billing-header: volatile\nYou are a concise coding assistant.",
            "tools": [
                {
                    "name": "read_file",
                    "description": "Read a file by path.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                }
            ],
            "messages": [{"role": "user", "content": "Hello <total_tokens>12</total_tokens>"}],
        }
    ).encode("utf-8")
    code, ct_body = _raw_chunked_post(port, "/v1/messages/count_tokens", api_key, ct_payload)
    assert code == 200 and json.loads(ct_body)["input_tokens"] > 0


def _step_three_tier_prefix_cache(port: int, hdr_an: dict[str, str], sched: Scheduler) -> None:
    sys_prompt = "Persistent system prompt for prefix caching."
    t1_msgs = [{"role": "user", "content": "Turn one"}]
    code, _, r1_raw = _http_post(
        port,
        "/v1/messages",
        {"system": sys_prompt, "messages": t1_msgs, "max_tokens": 1, "temperature": 0.0},
        hdr_an,
    )
    assert code == 200 and json.loads(r1_raw)["usage"]["output_tokens"] == 1, (code, r1_raw)
    assert int(sched.state.get("snap_pins", 0)) >= 1

    t2_msgs = [
        {"role": "user", "content": "Turn one"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "t1"},
                {"type": "text", "text": "ok1"},
            ],
        },
        {"role": "user", "content": "Turn two"},
    ]
    code, _, r2_raw = _http_post(
        port,
        "/v1/messages",
        {"system": sys_prompt, "messages": t2_msgs, "max_tokens": 1, "temperature": None, "top_k": 0},
        hdr_an,
    )
    assert code == 200, (code, r2_raw)
    r2 = json.loads(r2_raw)
    assert r2["usage"]["cache_read_input_tokens"] > 0
    assert int(sched.state.get("prefix_hits", 0)) >= 1

    # 3 concurrent Anthropic SSE streams (B=3 MTP batching + parks Turn 2 to SnapStore).
    sse_results: dict[int, tuple[int, list[tuple[str | None, str]]]] = {}
    sse_errors: list[tuple[int, BaseException]] = []
    sse_lock = threading.Lock()

    def _run_sse(idx: int, prompt: str) -> None:
        try:
            c, _, raw_b = _http_post(
                port,
                "/v1/messages",
                {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 10,
                    "temperature": 0.0,
                    "stream": True,
                },
                hdr_an,
            )
            with sse_lock:
                sse_results[idx] = (c, _parse_sse(raw_b))
        except BaseException as exc:  # noqa: BLE001
            with sse_lock:
                sse_errors.append((idx, exc))

    ths = [
        threading.Thread(target=_run_sse, args=(i, f"Independent stream prompt number {i} for batching."))
        for i in range(3)
    ]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=30.0)
        assert not t.is_alive(), "SSE worker thread timed out"
    assert not sse_errors, f"SSE worker errors: {sse_errors}"
    assert len(sse_results) == 3
    for i in range(3):
        c, evs = sse_results[i]
        assert c == 200 and evs[-1][0] == "message_stop"
        assert any(ev == "message_start" for ev, _ in evs)
    assert int(sched.state.get("mtp_steps", 0)) > 0
    assert int(sched.state.get("snap_parks", 0)) >= 1

    # Turn 3 extends Turn 2 -> restores parked Turn-2 prefix from SnapStore.
    t3_msgs = t2_msgs + [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "t2"},
                {"type": "text", "text": "ok2"},
            ],
        },
        {"role": "user", "content": "Turn three"},
    ]
    code, _, r3_raw = _http_post(
        port,
        "/v1/messages",
        {"system": sys_prompt, "messages": t3_msgs, "max_tokens": 6, "temperature": 0.0},
        hdr_an,
    )
    assert code == 200, (code, r3_raw)
    r3 = json.loads(r3_raw)
    assert r3["usage"]["cache_read_input_tokens"] > 0
    assert int(sched.state.get("snap_hits", 0)) >= 1


def _step_boundaries(port: int, hdr_oa: dict[str, str]) -> None:
    assert _http_post(port, "/v1/completions", {"prompt": "a", "max_tokens": 4, "temperature": 0.0}, hdr_oa)[0] == 200
    assert (
        _http_post(
            port,
            "/v1/completions",
            {"prompt": "x" * 65, "max_tokens": 4, "temperature": 0.8, "top_k": 10, "top_p": 1.0},
            hdr_oa,
        )[0]
        == 200
    )
    # pos + 6 >= max_len (248 tokens out of 256): MTP guard falls back to plain decode cleanly.
    assert (
        _http_post(
            port,
            "/v1/completions",
            {"prompt": [10] * 248, "max_tokens": 4, "temperature": 0.0},
            hdr_oa,
        )[0]
        == 200
    )
    # pos + T > max_len prefix-reuse boundary (pos=200, bucket T=64 -> 264 > 256, P1-4).
    assert (
        _http_post(
            port,
            "/v1/completions",
            {"prompt": [10] * 200, "max_tokens": 1, "temperature": 0.0},
            hdr_oa,
        )[0]
        == 200
    )
    code_re, _, raw_re = _http_post(
        port,
        "/v1/completions",
        {"prompt": [10] * 200 + [11] * 48, "max_tokens": 2, "temperature": 0.0},
        hdr_oa,
    )
    assert code_re == 200, (code_re, raw_re)
    assert json.loads(raw_re)["usage"]["prompt_tokens_details"]["cached_tokens"] >= 192

    # Over-limit prompt (len + 1 >= max_len=256) rejected synchronously with HTTP 400.
    assert (
        _http_post(
            port,
            "/v1/completions",
            {"prompt": [10] * 255, "max_tokens": 1, "temperature": 0.0},
            hdr_oa,
        )[0]
        == 400
    )


def _step_budget_and_stop(
    port: int,
    hdr_an: dict[str, str],
    hdr_oa: dict[str, str],
    ctx: ServerContext,
    sched: Scheduler,
) -> None:
    budget_max = len(ctx.think_wrap_ids) + 12
    code, _, b_raw = _http_post(
        port,
        "/v1/messages",
        {
            "messages": [{"role": "user", "content": "Think deeply."}],
            "thinking": {"type": "enabled", "budget_tokens": 2},
            "max_tokens": budget_max,
            "temperature": 0.0,
        },
        hdr_an,
    )
    assert code == 200
    b_res = json.loads(b_raw)
    types_b = [blk["type"] for blk in b_res["content"]]
    assert "thinking" in types_b and "text" in types_b
    assert "thinking budget is used up" in b_res["content"][0]["thinking"]

    code, _, g1_raw = _http_post(
        port,
        "/v1/completions",
        {"prompt": "Once upon", "max_tokens": 16, "temperature": 0.0},
        hdr_oa,
    )
    assert code == 200
    g1 = json.loads(g1_raw)
    g_text = g1["choices"][0]["text"]
    assert len(g_text) >= 6, f"Unexpected short greedy output: {g_text!r}"
    stop_str = g_text[3:6]
    code, _, g2_raw = _http_post(
        port,
        "/v1/completions",
        {"prompt": "Once upon", "max_tokens": 16, "temperature": 0.0, "stop": [stop_str]},
        hdr_oa,
    )
    assert code == 200
    g2 = json.loads(g2_raw)
    assert g2["choices"][0]["text"] == g_text[: g_text.index(stop_str)]
    assert g2["usage"]["completion_tokens"] < g1["usage"]["completion_tokens"]
    _wait_idle(sched)


def _step_disconnect_and_queue_429(
    port: int,
    api_key: str,
    hdr_oa: dict[str, str],
    sched: Scheduler,
) -> None:
    disc_body = json.dumps(
        {"messages": [{"role": "user", "content": "Long stream"}], "max_tokens": 32, "stream": True}
    ).encode("utf-8")
    with socket.create_connection(("127.0.0.1", port), timeout=10.0) as s:
        s.sendall(
            b"POST /v1/messages HTTP/1.0\r\nx-api-key: "
            + api_key.encode("ascii")
            + f"\r\nContent-Length: {len(disc_body)}\r\n\r\n".encode("ascii")
            + disc_body
        )
        buf = b""
        while b"data:" not in buf:
            chunk = s.recv(512)
            if not chunk:
                break
            buf += chunk
    _wait_idle(sched)

    assert sched.pause(timeout=15.0)
    q_codes: list[tuple[int, str | None]] = []
    q_errors: list[tuple[int, BaseException]] = []
    q_lock = threading.Lock()

    def _burst(i: int) -> None:
        try:
            c, h, _ = _http_post(
                port,
                "/v1/completions",
                {"prompt": f"burst {i}", "max_tokens": 4, "temperature": 0.0},
                hdr_oa,
            )
            with q_lock:
                q_codes.append((c, h.get("retry-after")))
        except BaseException as exc:  # noqa: BLE001
            with q_lock:
                q_errors.append((i, exc))

    # max_queue=3 -> 4 concurrent requests while paused guarantee 3 queued (200) + 1 rejected (429 Retry-After: 5).
    burst_ths = [threading.Thread(target=_burst, args=(i,)) for i in range(4)]
    for t in burst_ths:
        t.start()
    deadline_q = time.monotonic() + 10.0
    while time.monotonic() < deadline_q:
        with q_lock:
            if len(q_codes) >= 1 and len(sched.pending) == 3:
                break
        time.sleep(0.02)
    sched.resume()
    for t in burst_ths:
        t.join(timeout=20.0)
        assert not t.is_alive(), "Queue burst worker thread timed out"
    assert not q_errors, f"Queue burst worker errors: {q_errors}"
    assert sorted(c for c, _ in q_codes) == [200, 200, 200, 429], q_codes
    assert any(c == 429 and ra == "5" for c, ra in q_codes), q_codes


def run_harness(*, verbose: bool = True) -> dict[str, Any]:
    """Run the full E2E CPU TP=8 harness and return timing & telemetry summary (clean teardown)."""
    t0 = time.perf_counter()

    def _log(msg: str) -> None:
        if verbose:
            print(f"[{time.perf_counter() - t0:5.2f}s] {msg}", flush=True)

    assert len(jax.devices()) == 8, (
        f"harness_serve requires 8 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=8), "
        f"got {len(jax.devices())}"
    )

    cfg = build_harness_cfg()
    tok = build_harness_tokenizer(cfg.vocab_size)
    renderer = ChatTemplateRenderer(HARNESS_TEMPLATE, eos_token="<|im_end|>")
    im_end = tok.token_to_id("<|im_end|>")
    eot = tok.token_to_id("<|endoftext|>")
    assert im_end is not None and eot is not None
    stop_ids = (im_end, eot)

    mesh = make_mesh(shape=(4, 2))
    params, specs = init_random_params(cfg, seed=7, mesh=mesh, has_mtp=True)

    api_key = "sk-harness-local"
    hdr_oa = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    hdr_an = {"x-api-key": api_key, "Content-Type": "application/json"}

    with tempfile.TemporaryDirectory(prefix="qwen38_harness_aot_") as aot_dir:
        eng_holder: dict[str, Any] = {}
        aot.reset()
        aot.configure(
            write_dir=aot_dir,
            context=lambda: aot.engine_context(eng_holder["eng"]),
            log=lambda *_: None,
        )
        eng = Qwen38Engine(cfg, params, specs, mesh, jit_wrapper=aot.jit, n_cand_target=64, n_cand_draft=32)
        eng_holder["eng"] = eng
        policy = MtpPolicy()
        sched = Scheduler(
            eng,
            stop_ids=stop_ids,
            max_streams=3,
            max_sets=3,
            max_queue=3,
            prefill_buckets=(64,),
            system_end=make_system_end_fn(tok.encode_ids, base_min=32),
            snap_host_gb=1.0,
            base_min=32,
            snap_min=16,
            spec=policy,
            seed=0,
            log=lambda *_: None,
        )
        ctx = ServerContext(
            sched,
            tok,
            renderer,
            model_name="qwen3.8-mini-e2e",
            api_key=api_key,
            stop_ids=stop_ids,
            keepalive_s=15.0,
            log=lambda *_: None,
        )
        srv = create_server(ctx, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        srv_th: threading.Thread | None = None

        try:
            _log("1/8 Warming up AOT programs (B=1..3, prefill=64, SnapStore) & calibrating MTP(B=1)...")
            sched.warmup(batch_sizes=(1, 2, 3), with_snapstore=True, calibrate_mtp=False)
            policy.calibrate(eng, batch_sizes=(1,), warmup_discard=1, measure_steps=1)
            assert 1 in policy.costs
            # Force MTP selection on compute-bound CPU so real mtp_step_rows executes at B=1, 2, 3.
            policy.costs = {1: (10.0, 9.0), 2: (10.0, 9.0), 3: (10.0, 9.0)}
            assert int(aot.STORE.stats["exported"]) > 0 and int(aot.STORE.stats["failed"]) == 0

            sched.start()
            srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
            srv_th.start()

            _log("2/8 Checking /health, /v1/models auth, and chunked /v1/messages/count_tokens (+ tools)...")
            _step_health_and_count_tokens(port, api_key)

            _log("3/8 Verifying 3-tier prefix cache (pin -> HBM hit -> B=3 MTP SSE park -> SnapStore restore)...")
            _step_three_tier_prefix_cache(port, hdr_an, sched)

            _log("4/8 Checking boundary lengths (L=1, 65, 248, pos+T>max_len reuse, 255->400) & top_k/top_p...")
            _step_boundaries(port, hdr_oa)

            _log("5-6/8 Checking thinking.budget_tokens forced </think> & stop-sequence cancellation...")
            _step_budget_and_stop(port, hdr_an, hdr_oa, ctx, sched)

            _log("7-8/8 Checking mid-stream SSE disconnect & bounded queue 429 Retry-After: 5...")
            _step_disconnect_and_queue_429(port, api_key, hdr_oa, sched)

            elapsed_s = time.perf_counter() - t0
            summary = {
                "elapsed_s": round(elapsed_s, 2),
                "mtp_steps": int(sched.state.get("mtp_steps", 0)),
                "prefix_hits": int(sched.state.get("prefix_hits", 0)),
                "snap_pins": int(sched.state.get("snap_pins", 0)),
                "snap_parks": int(sched.state.get("snap_parks", 0)),
                "snap_hits": int(sched.state.get("snap_hits", 0)),
                "aot_exported": int(aot.STORE.stats["exported"]),
                "requests": ctx.snapshot_stats()["requests"],
                "rejected": ctx.snapshot_stats()["rejected"],
            }
            _log(f"HARNESS OK ({summary})")
            return summary
        finally:
            srv.shutdown()
            srv.server_close()
            if srv_th is not None:
                srv_th.join(timeout=5.0)
            sched.stop(timeout=30.0)
            aot.reset()


if __name__ == "__main__":
    res = run_harness(verbose=True)
    assert res["elapsed_s"] < 60.0, f"Harness exceeded 60s budget: {res['elapsed_s']}s"
