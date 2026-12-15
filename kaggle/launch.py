#!/usr/bin/env python3
"""Stdlib-only Kaggle TPU v5e-8 launcher for qwen38-tpu-engine.

Usage:
    python kaggle/launch.py serve [--precision w8a16] [--kv-dtype bf16] [--mtp 3]
    python kaggle/launch.py build-cache [--precision w8a16] [--kv-dtype bf16] [--streams 3]
    python kaggle/launch.py status [--follow]
    python kaggle/launch.py stop

Zero third-party imports; interacts with Kaggle via `kaggle` CLI and tracks session
credentials strictly in local `~/.qwen38-tpu-engine.json` (mode `0o600`). The API key
never transits `ntfy.sh`, and all external `ntfy.sh` fields are strictly validated and
sanitized against shell and terminal ANSI escape injection.
"""

from __future__ import annotations

import argparse
import ast
import base64
import collections
import gzip
import io
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
KERNEL_SRC = HERE / "serve_kaggle.py"
STATE_FILE = Path.home() / ".qwen38-tpu-engine.json"

DEFAULT_WEIGHTS_MODEL = "ugvfpdcuwfnh/qwen3-8-27b/transformers/transformers-bf16/1"
DEFAULT_WEIGHTS_DATASET = ""
MAX_SCRIPT_BYTES = 500_000
MAX_NTFY_BYTES = 1024 * 1024  # 1 MiB response cap (CWE-400)
_MAX_SEEN_IDS = 4096

# Reject reserved subdomains (`api`, `update`, `www`) and any trailing path chars (P0-4).
VALID_ENDPOINT_RE = re.compile(
    r"^https://(?!api\.|update\.|www\.)[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com$"
)
VALID_MODEL_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
_DATASET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}/[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
_MODEL_SOURCE_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}/[A-Za-z0-9][A-Za-z0-9_-]{0,99}"
    r"/[A-Za-z0-9][A-Za-z0-9_-]{0,63}/[A-Za-z0-9][A-Za-z0-9_.-]{0,99}(?:/[0-9]{1,6})?$"
)
_TOPIC_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_STATUS_RE = re.compile(r'has status\s+"?(?:KernelWorkerStatus\.)?(\w+)"?', re.IGNORECASE)
_ANSI_RE = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-9;?]*[ -/]*[@-~]|[@-Z\\-_])")
_TERMINAL_STATUSES = frozenset({"ERROR", "CANCELACKNOWLEDGED", "CANCELLED", "COMPLETE"})

PHASE_TEXT: dict[str, str] = {
    "install": "Building pure-JAX runtime in /tmp/venv with uv (~30-60 s)...",
    "installed": "Pure-JAX runtime ready.",
    "cache-missing": "No AOT/XLA cache dataset attached — cold compile (~4-10 min).",
    "loading": "Streaming weights onto 8 TPU v5e chips...",
    "auto-shutdown": "Keepalive window ended — kernel shut down cleanly.",
    "stopped": "Server exited unexpectedly.",
}


def say(msg: str) -> None:
    print(time.strftime("[%H:%M] ") + msg, flush=True)


def sanitize_terminal(text: Any, *, allow_newlines: bool = False) -> str:
    """Strip ANSI CSI/OSC escape sequences and C0/C1 control characters from untrusted text."""
    cleaned = _ANSI_RE.sub("", str(text))
    out_chars: list[str] = []
    for ch in cleaned:
        code = ord(ch)
        if allow_newlines and ch in ("\n", "\t"):
            out_chars.append(ch)
        elif code >= 0x20 and not (0x7F <= code <= 0x9F):
            out_chars.append(ch)
    return "".join(out_chars)


def _validate_slug(val: str, label: str) -> str:
    s = val.strip()
    if not _SLUG_RE.fullmatch(s):
        sys.exit(f"Invalid {label} {val!r}: expected alphanumeric slug [A-Za-z0-9_-]")
    return s


def _validate_dataset(val: str, label: str) -> str:
    s = val.strip()
    if not _DATASET_RE.fullmatch(s):
        sys.exit(f"Invalid {label} {val!r}: expected 'owner/slug' format")
    return s


def _validate_model_source(val: str, label: str) -> str:
    s = val.strip()
    if not _MODEL_SOURCE_RE.fullmatch(s):
        sys.exit(
            f"Invalid {label} {val!r}: expected 'owner/model/framework/variation[/version]' format"
        )
    return s


def _kaggle_cmd() -> list[str]:
    exe = shutil.which("kaggle")
    if exe:
        return [exe]
    return [sys.executable, "-m", "kaggle"]


def run_kaggle(
    *args: str,
    stdin_text: str | None = None,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    """Run Kaggle CLI safely without letting local `kaggle/` directory shadow `python -m kaggle`."""
    cmd = [*_kaggle_cmd(), *args]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    try:
        return subprocess.run(
            cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            cwd=tempfile.gettempdir(),
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"kaggle command timed out after {timeout:.0f}s")


def check_kaggle_auth() -> None:
    r = run_kaggle("kernels", "list", "-m", "--page-size", "1")
    if r.returncode != 0:
        err = ((r.stderr or "") + "\n" + (r.stdout or "")).strip()
        sys.exit(
            "Kaggle CLI is not installed or not authenticated.\n"
            "Install `kaggle` and place `~/.kaggle/kaggle.json` (mode 0600).\n\n"
            f"Error:\n{err}"
        )


def detect_kaggle_username(cli_user: str | None) -> str:
    if cli_user:
        return _validate_slug(cli_user, "--user")
    r = run_kaggle("config", "view")
    combined = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"username[:=]\s*(\S+)", combined)
    if m and m.group(1).strip("'\"") not in ("None", "-", ""):
        return _validate_slug(m.group(1).strip("'\""), "kaggle username")
    sys.exit("Could not detect Kaggle username — pass `--user <username>`.")


def build_engine_b64(repo_root: Path = REPO_ROOT) -> str:
    """Package `engine/*.py`, `server/*.py`, and clean `serve_kaggle.py` worker into deterministic base64 tar.gz."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            entries: list[tuple[Path, str]] = []
            for pkg in ("engine", "server"):
                pkg_dir = repo_root / pkg
                for py_file in sorted(pkg_dir.glob("*.py")):
                    entries.append((py_file, f"{pkg}/{py_file.name}"))
            worker_src = repo_root / "kaggle" / "serve_kaggle.py"
            entries.append((worker_src, "qwen38_kaggle_worker.py"))

            for src_path, arcname in entries:
                data = src_path.read_bytes()
                ti = tarfile.TarInfo(name=arcname)
                ti.size = len(data)
                ti.mode = 0o644
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                tf.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_kernel_script(
    cfg: Mapping[str, Any],
    *,
    kernel_src: Path = KERNEL_SRC,
    repo_root: Path = REPO_ROOT,
) -> str:
    """Inject `CFG` and `ENGINE_B64` into `serve_kaggle.py` and verify syntax + `< 500 KB` cap."""
    src = kernel_src.read_text(encoding="utf-8")
    b64_payload = build_engine_b64(repo_root)

    cfg_line = f"CFG: dict[str, Any] | None = {dict(cfg)!r}"
    src, n_cfg = re.subn(
        r"^CFG(?:\s*:[^=]+)?\s*=\s*None\s+#\s*__LAUNCHER_CONFIG__.*$",
        lambda _m: cfg_line,
        src,
        count=1,
        flags=re.MULTILINE,
    )
    if n_cfg != 1:
        raise RuntimeError(f"{kernel_src} is missing the __LAUNCHER_CONFIG__ anchor line")

    eng_line = f'ENGINE_B64: str = "{b64_payload}"'
    src, n_eng = re.subn(
        r'^ENGINE_B64(?:\s*:[^=]+)?\s*=\s*""\s+#\s*__ENGINE__.*$',
        lambda _m: eng_line,
        src,
        count=1,
        flags=re.MULTILINE,
    )
    if n_eng != 1:
        raise RuntimeError(f"{kernel_src} is missing the __ENGINE__ anchor line")

    size = len(src.encode("utf-8"))
    if size >= MAX_SCRIPT_BYTES:
        raise RuntimeError(f"Generated kernel script is {size} bytes (limit < {MAX_SCRIPT_BYTES} bytes)")
    ast.parse(src, filename=kernel_src.name)
    return src


def build_kernel_metadata(
    user: str,
    slug: str,
    code_file: str,
    datasets: Sequence[str],
    models: Sequence[str] = (),
) -> dict[str, Any]:
    clean_datasets = [d.strip() for d in datasets if d and d.strip()]
    clean_models = [m.strip() for m in models if m and m.strip()]
    return {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_tpu": "true",
        "enable_internet": "true",
        "dataset_sources": clean_datasets,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": clean_models,
    }


def _write_atomic_0600(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def save_state(state: Mapping[str, Any], path: Path | None = None) -> None:
    """Atomically write local launch state with strict `0o600` permissions (no world-readable window)."""
    _write_atomic_0600(STATE_FILE if path is None else path, json.dumps(dict(state), indent=2))


def load_state(path: Path | None = None) -> dict[str, Any]:
    target = STATE_FILE if path is None else path
    if not target.is_file():
        sys.exit(f"No launch state found at {target} — run `python kaggle/launch.py serve` first.")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        sys.exit(f"Corrupt or unreadable launch state at {target}: {e}")
    if not isinstance(data, dict) or not _DATASET_RE.fullmatch(str(data.get("kernel") or "")):
        sys.exit(f"Invalid launch state at {target}: missing valid 'kernel' slug")
    topic = str(data.get("topic") or "")
    if not _TOPIC_RE.fullmatch(topic):
        sys.exit(f"Invalid launch state at {target}: missing valid 'topic'")
    return dict(data)


def parse_kernel_status(output: str) -> str:
    """Parse Kaggle CLI v1.6 / v1.7 / v1.8 kernel status output into normalized uppercase."""
    m = _STATUS_RE.search(output)
    return m.group(1).upper() if m else "UNKNOWN"


def _remember_seen_id(seen_ids: collections.OrderedDict[str, None] | set[str], msg_id: str) -> None:
    if isinstance(seen_ids, collections.OrderedDict):
        seen_ids[msg_id] = None
        while len(seen_ids) > _MAX_SEEN_IDS:
            seen_ids.popitem(last=False)
    else:
        if len(seen_ids) >= _MAX_SEEN_IDS:
            seen_ids.clear()
        seen_ids.add(msg_id)


def read_ntfy_events(
    topic: str,
    since: int,
    seen_ids: collections.OrderedDict[str, None] | set[str],
) -> list[tuple[int, dict[str, Any]]]:
    """Poll `ntfy.sh` with a strict `1 MiB` read cap, safe JSON validation, and bounded ID dedup."""
    if not _TOPIC_RE.fullmatch(topic):
        return []
    safe_topic = urllib.parse.quote(topic, safe="")
    try:
        url = f"https://ntfy.sh/{safe_topic}/json?poll=1&since={int(since)}"
        with urllib.request.urlopen(url, timeout=15) as r:
            raw_bytes = r.read(MAX_NTFY_BYTES + 1)
        if len(raw_bytes) > MAX_NTFY_BYTES:
            raw_bytes = raw_bytes[:MAX_NTFY_BYTES]
        body = raw_bytes.decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return []

    events: list[tuple[int, dict[str, Any]]] = []
    for line in body.splitlines():
        try:
            wrapper = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(wrapper, dict) or wrapper.get("event") != "message":
            continue
        msg_id = str(wrapper.get("id") or "")
        if msg_id and msg_id in seen_ids:
            continue
        try:
            payload = json.loads(wrapper.get("message", "{}"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(payload, dict):
            continue
        try:
            ts = int(wrapper.get("time", since))
        except (TypeError, ValueError):
            ts = int(since)
        if msg_id:
            _remember_seen_id(seen_ids, msg_id)
        events.append((ts, payload))
    return events


def format_ready_banner(ev: Mapping[str, Any], local_api_key: str) -> str:
    """Render READY banner validating endpoint/model/max_len and shell-quoting all interpolated tokens."""
    endpoint = str(ev.get("endpoint") or "")
    endpoint_valid = bool(VALID_ENDPOINT_RE.fullmatch(endpoint))
    endpoint_display = endpoint if endpoint_valid else f"<unverified endpoint: {sanitize_terminal(endpoint)!r}>"

    raw_model = str(ev.get("model") or "qwen3.8-27b")
    model_valid = bool(VALID_MODEL_RE.fullmatch(raw_model))
    model_display = raw_model if model_valid else "<unverified model>"

    raw_max_len = ev.get("max_model_len", 262144)
    max_len_valid = isinstance(raw_max_len, int) and not isinstance(raw_max_len, bool) and (1 <= raw_max_len <= 10_000_000)
    max_len_val = raw_max_len if max_len_valid else 262144

    lines = [
        "",
        "=" * 70,
        "  YOUR QWEN3.8 TPU v5e-8 ENDPOINT IS LIVE",
        f"  base URL : {endpoint_display}",
        f"  API key  : {sanitize_terminal(local_api_key)}",
        f"  model    : {model_display}   (context: {max_len_val})",
        "=" * 70,
    ]
    if endpoint_valid and model_valid and max_len_valid:
        q_base = shlex.quote(endpoint)
        q_v1 = shlex.quote(f"{endpoint}/v1")
        q_key = shlex.quote(local_api_key)
        q_model = shlex.quote(raw_model)
        lines.extend(
            [
                "",
                "Claude Code:",
                f"  ANTHROPIC_BASE_URL={q_base} \\",
                f"  ANTHROPIC_AUTH_TOKEN={q_key} \\",
                f"  ANTHROPIC_MODEL={q_model} \\",
                f"  ANTHROPIC_SMALL_FAST_MODEL={q_model} \\",
                f"  CLAUDE_CODE_MAX_CONTEXT_TOKENS={max_len_val} claude",
                "",
                "OpenAI / Codex CLI:",
                f"  OPENAI_BASE_URL={q_v1} OPENAI_API_KEY={q_key}",
                "",
            ]
        )
    return "\n".join(lines)


def _safe_endpoint_label(raw: Any) -> str:
    s = str(raw or "")
    return s if VALID_ENDPOINT_RE.fullmatch(s) else f"<unverified: {sanitize_terminal(s)!r}>"


def render_event(ev: Mapping[str, Any], *, local_api_key: str = "") -> None:
    phase = sanitize_terminal(ev.get("phase", "?"))
    if phase == "ready":
        print(format_ready_banner(ev, local_api_key), flush=True)
        ka = sanitize_terminal(ev.get("keepalive_min", "?"))
        say(
            f"Serving for up to {ka} min from T0. "
            "Ctrl-C detaches safely; use `python kaggle/launch.py stop` to terminate."
        )
    elif phase == "loaded":
        say(
            f"Weights loaded in {sanitize_terminal(ev.get('minutes', '?'))} min "
            f"(free chip-0 HBM: {sanitize_terminal(ev.get('hbm_free_gb', '?'))} GB)."
        )
    elif phase == "warmed":
        say(f"Warm-up done in {sanitize_terminal(ev.get('minutes', '?'))} min ({sanitize_terminal(ev.get('aot', ''))}).")
    elif phase == "cache-restored":
        if ev.get("covers_this_config", False):
            say("AOT/XLA cache dataset matches this config — fast startup.")
        else:
            say(f"Cache dataset attached with mismatches ({sanitize_terminal(ev.get('reasons', []))}) — missing graphs will compile.")
    elif phase == "cache-built":
        say(
            f"Cache bundle built ({sanitize_terminal(ev.get('size_gb', '?'))} GB, "
            f"{sanitize_terminal(ev.get('aot', ''))}). Download via `kaggle kernels output`."
        )
    elif phase == "tunnel-url":
        say(f"Tunnel URL live: {_safe_endpoint_label(ev.get('endpoint'))} (verifying external reachability...)")
    elif phase == "heartbeat":
        say(
            f"Heartbeat: {sanitize_terminal(ev.get('up_min', '?'))} min up, "
            f"requests={sanitize_terminal(ev.get('requests', 0))} ({_safe_endpoint_label(ev.get('endpoint'))})"
        )
    elif phase == "failed":
        say(f"FAILED at step {sanitize_terminal(ev.get('step', '?'))}.")
        if ev.get("tail"):
            print(sanitize_terminal(ev["tail"], allow_newlines=True), flush=True)
    else:
        fallback = sanitize_terminal(json.dumps({k: v for k, v in ev.items() if k != "phase"}))
        say(PHASE_TEXT.get(phase, f"{phase} {fallback}"))


def _drain_and_render(
    topic: str,
    since: int,
    seen_ids: collections.OrderedDict[str, None] | set[str],
    local_api_key: str,
) -> tuple[int, bool, bool]:
    """Fetch new `ntfy.sh` events, render them, and return `(new_since, saw_any, saw_terminal)`."""
    saw_any = False
    for ts, ev in read_ntfy_events(topic, since, seen_ids):
        since = max(since, ts)
        saw_any = True
        render_event(ev, local_api_key=local_api_key)
        if ev.get("phase") in ("failed", "auto-shutdown", "stopped", "cache-built"):
            return since, True, True
    return since, saw_any, False


def watch_kernel(
    kernel: str,
    topic: str,
    *,
    local_api_key: str = "",
    initial_since: int | None = None,
    seen_ids: collections.OrderedDict[str, None] | None = None,
) -> None:
    since = int(time.time()) - 600 if initial_since is None else int(initial_since)
    seen = seen_ids if seen_ids is not None else collections.OrderedDict()
    last_status: str | None = None
    seen_boot = bool(seen)
    try:
        while True:
            since, saw_any, terminal = _drain_and_render(topic, since, seen, local_api_key)
            if saw_any:
                seen_boot = True
            if terminal:
                return
            r = run_kaggle("kernels", "status", kernel)
            status = parse_kernel_status((r.stdout or "") + "\n" + (r.stderr or ""))
            if status != last_status:
                if status == "QUEUED":
                    say("Kaggle: queued — waiting for a TPU v5e-8 slot...")
                elif status == "RUNNING" and not seen_boot:
                    say("Kaggle: VM provisioning and attaching datasets...")
                elif status in _TERMINAL_STATUSES:
                    # Final event drain so terminal `failed`/`cache-built` messages aren't missed (P1-3).
                    _drain_and_render(topic, since, seen, local_api_key)
                    say(f"Kernel finished with status {status}.")
                    return
                last_status = status
            time.sleep(30)
    except KeyboardInterrupt:
        say(
            "Detached cleanly. The TPU session keeps running — "
            "`python kaggle/launch.py status -f` re-attaches, `... stop` kills it."
        )


def _validate_common_args(args: argparse.Namespace) -> None:
    if args.max_len <= 0 or args.max_len % 8192 != 0:
        sys.exit(f"--max-len must be a positive multiple of 8192, got {args.max_len}")
    if args.streams < 1:
        sys.exit(f"--streams must be >= 1, got {args.streams}")
    if args.sets is not None and args.sets < args.streams:
        sys.exit(f"--sets ({args.sets}) must be >= --streams ({args.streams})")
    if hasattr(args, "keepalive_min") and not (1 <= args.keepalive_min <= 530):
        sys.exit(f"--keepalive-min must be in [1, 530], got {args.keepalive_min}")
    if args.slug:
        _validate_slug(args.slug, "--slug")
    if args.user:
        _validate_slug(args.user, "--user")
    if args.weights_dataset:
        _validate_dataset(args.weights_dataset, "--weights-dataset")
    elif args.weights_model:
        _validate_model_source(args.weights_model, "--weights-model")
    else:
        sys.exit("Specify either --weights-model or --weights-dataset")
    if getattr(args, "cache_dataset", ""):
        _validate_dataset(args.cache_dataset, "--cache-dataset")


def _build_launch_cfg(args: argparse.Namespace, *, mode: str, topic: str, api_key: str) -> dict[str, Any]:
    sets_val = args.sets if args.sets is not None else (args.streams + 1)
    weights_ds = (args.weights_dataset or "").strip()
    weights_model = "" if weights_ds else (args.weights_model or "").strip()
    return {
        "mode": mode,
        "weights_dataset": weights_ds,
        "weights_model": weights_model,
        "cache_dataset": (getattr(args, "cache_dataset", "") or "").strip(),
        "precision": args.precision,
        "kv_dtype": args.kv_dtype,
        "max_len": args.max_len,
        "streams": args.streams,
        "sets": sets_val,
        "mtp": args.mtp,
        "gdn_backend": args.gdn_backend,
        "reasoning_effort_default": getattr(args, "reasoning_effort", "xhigh"),
        "keepalive_min": getattr(args, "keepalive_min", 480),
        "ntfy_topic": topic,
        "api_key": api_key,
        "verbose": bool(getattr(args, "verbose", False)),
    }


def _stage_or_push(
    args: argparse.Namespace,
    *,
    mode: str,
    default_slug: str,
) -> None:
    _validate_common_args(args)
    topic = "q38-" + secrets.token_hex(16)
    api_key = ("sk-q38-" + secrets.token_hex(16)) if mode == "serve" else ""
    cfg = _build_launch_cfg(args, mode=mode, topic=topic, api_key=api_key)
    rendered = render_kernel_script(cfg)
    slug = args.slug or default_slug
    code_file = "serve_kaggle.py" if mode == "serve" else "build_cache_kaggle.py"
    datasets: list[str] = [cfg["weights_dataset"]] if cfg["weights_dataset"] else []
    models: list[str] = [cfg["weights_model"]] if cfg["weights_model"] else []
    if mode == "serve" and cfg["cache_dataset"]:
        datasets.append(cfg["cache_dataset"])

    if args.dry_run:
        out_dir = Path(args.dry_run)
        out_dir.mkdir(parents=True, exist_ok=True)
        user = (args.user or "dryrun-user").strip()
        meta = build_kernel_metadata(user, slug, code_file, datasets, models)
        _write_atomic_0600(out_dir / code_file, rendered)
        (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        say(
            f"Dry-run staged in {out_dir}: {code_file} ({len(rendered.encode('utf-8'))} bytes < {MAX_SCRIPT_BYTES}), "
            f"datasets={meta['dataset_sources']}, models={meta['model_sources']}"
        )
        return

    check_kaggle_auth()
    user = detect_kaggle_username(args.user)
    meta = build_kernel_metadata(user, slug, code_file, datasets, models)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        _write_atomic_0600(td_path / code_file, rendered)
        (td_path / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        say(f"Pushing {user}/{slug} (mode={mode}, TPU v5e-8, {len(rendered.encode('utf-8')) // 1024} KB)...")
        r = run_kaggle("kernels", "push", "-p", str(td_path))
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        if r.returncode != 0 or "successfully pushed" not in out.lower():
            sys.exit(f"Kaggle push failed:\n{out}")
        for ln in out.splitlines():
            low = ln.lower()
            if "not valid dataset sources" in low or "not valid model sources" in low:
                say(f"WARNING: {ln.strip()}")

    save_state({"kernel": f"{user}/{slug}", "topic": topic, "api_key": api_key, "mode": mode})
    say(f"Pushed {user}/{slug}. Local credentials saved to {STATE_FILE} (mode 0600).")
    watch_kernel(f"{user}/{slug}", topic, local_api_key=api_key)


def cmd_serve(args: argparse.Namespace) -> None:
    _stage_or_push(args, mode="serve", default_slug="qwen38-tpu-serve")


def cmd_build_cache(args: argparse.Namespace) -> None:
    _stage_or_push(args, mode="build-cache", default_slug="qwen38-cache-builder")


def cmd_status(args: argparse.Namespace) -> None:
    st = load_state()
    local_key = str(st.get("api_key", ""))
    say(f"Kernel: {st['kernel']} (mode={st.get('mode', 'serve')})")
    r = run_kaggle("kernels", "status", st["kernel"])
    say(((r.stdout or "") + "\n" + (r.stderr or "")).strip())
    seen_ids: collections.OrderedDict[str, None] = collections.OrderedDict()
    since = int(time.time()) - 24 * 3600
    events = read_ntfy_events(st["topic"], since, seen_ids)
    recent = events[-10:]
    # Re-surface latest READY banner if heartbeats pushed it out of the last 10 events (P1-3).
    last_ready = next((ev for _, ev in reversed(events) if ev.get("phase") == "ready"), None)
    if last_ready is not None and not any(ev.get("phase") == "ready" for _, ev in recent):
        render_event(last_ready, local_api_key=local_key)
    for ts, ev in recent:
        since = max(since, ts)
        render_event(ev, local_api_key=local_key)
    if args.follow:
        watch_kernel(st["kernel"], st["topic"], local_api_key=local_key, initial_since=since, seen_ids=seen_ids)


def cmd_stop(_args: argparse.Namespace) -> None:
    st = load_state()
    say(f"Deleting kernel {st['kernel']} (terminates active TPU session)...")
    r = run_kaggle("kernels", "delete", st["kernel"], stdin_text="yes\n")
    out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
    if r.returncode != 0:
        sys.exit(f"Failed to stop kernel {st['kernel']} (rc={r.returncode}):\n{out}")
    say(out or "done")


def _add_engine_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--user", help="Kaggle username (auto-detected via `kaggle config view` if omitted)")
    parser.add_argument("--slug", help="Kaggle kernel slug override")
    parser.add_argument("--precision", default="w8a16", choices=["w8a16", "bf16"], help="Weight precision")
    parser.add_argument("--kv-dtype", default="bf16", choices=["bf16", "int8"], help="KV cache dtype")
    parser.add_argument("--max-len", type=int, default=262144, help="Context length (multiple of 8192)")
    parser.add_argument("--streams", type=int, default=3, help="Max concurrent decode streams")
    parser.add_argument("--sets", type=int, default=None, help="Total HBM cache sets (default: streams + 1)")
    parser.add_argument("--mtp", type=int, default=3, choices=[0, 3], help="Speculative MTP tokens (0 or 3)")
    parser.add_argument("--gdn-backend", default="xla", choices=["xla", "pallas"], help="GDN recurrent backend")
    parser.add_argument(
        "--weights-model",
        default=DEFAULT_WEIGHTS_MODEL,
        help="Kaggle Model ref 'owner/model/framework/variation[/version]' for BF16 weights",
    )
    parser.add_argument(
        "--weights-dataset",
        default=DEFAULT_WEIGHTS_DATASET,
        help="Optional Kaggle dataset slug 'owner/slug' (overrides --weights-model if set)",
    )
    parser.add_argument("--verbose", action="store_true", help="Stream verbose install/runtime logs")
    parser.add_argument("--dry-run", metavar="DIR", help="Stage packaged script & metadata into DIR without pushing")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Push serving kernel to Kaggle TPU v5e-8 and watch startup")
    _add_engine_flags(p_serve)
    p_serve.add_argument("--cache-dataset", default="", help="Optional attached AOT/XLA cache_bundle dataset")
    p_serve.add_argument(
        "--reasoning-effort",
        default="xhigh",
        choices=["xhigh", "medium", "low"],
        help="Default Qwen3.8 reasoning_effort",
    )
    p_serve.add_argument("--keepalive-min", type=int, default=480, help="Auto-shutdown window from T0 (1..530 min)")
    p_serve.set_defaults(fn=cmd_serve)

    p_cache = sub.add_parser("build-cache", help="Push kernel that builds reusable AOT + XLA cache_bundle dataset")
    _add_engine_flags(p_cache)
    p_cache.set_defaults(fn=cmd_build_cache)

    p_status = sub.add_parser("status", help="Show current kernel status and recent events")
    p_status.add_argument("--follow", "-f", action="store_true", help="Follow events until completion")
    p_status.set_defaults(fn=cmd_status)

    p_stop = sub.add_parser("stop", help="Terminate the active Kaggle TPU kernel")
    p_stop.set_defaults(fn=cmd_stop)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
