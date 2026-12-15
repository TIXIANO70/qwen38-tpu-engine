#!/usr/bin/env python3
"""Self-contained Kaggle TPU v5e-8 bootstrap and runtime server for qwen38-tpu-engine.

Pushed to Kaggle as a private script kernel by `kaggle/launch.py` (which injects `CFG` and
`ENGINE_B64`), or executed standalone from a repository checkout / `serve_config.json`.

Architecture (Spec §5.4):
1. Outer bootstrap process is 100% Python stdlib — NEVER imports `jax` or `numpy`, so `/dev/vfio/*`
   is never bound to Kaggle's stale system `libtpu`.
2. Pre-flight runs in an ephemeral subprocess (timeout 180 s) checking mounted datasets, Internet,
   and TPU presence before releasing `/dev/vfio/*`.
3. Cleans and extracts `ENGINE_B64` (`engine/`, `server/`, `qwen38_kaggle_worker.py`) into `/tmp/app`
   with strict allowlist tar validation (`isfile`/`isdir`, `filter="data"`, unpacked byte cap).
4. Reads `manifest.json` from any attached `cache_dataset` BEFORE creating `/tmp/venv` via `uv`
   so `jax`/`libtpu` pins match `AOTDiskCache.tag` (zero PyTorch, zero transformers), with retry
   without `--exclude-newer` and manifest-pinned `pip` fallback.
5. Prepares `/tmp/jax_cache` (clean in `build-cache`, disk-checked writable copy in `serve`), writes
   `/tmp/app/runtime_cfg.json` (`0o600`, unlinked immediately after worker read & on exit), and spawns
   `/tmp/venv/bin/python /tmp/app/qwen38_kaggle_worker.py --worker-config ...` with
   `TPU_LIBRARY_PATH` unset, `JAX_COMPILATION_CACHE_DIR=/tmp/jax_cache`,
   `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0`, `JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1`,
   and `QWEN38_T0` preserved across subprocess launch.
"""

from __future__ import annotations

import argparse
import base64
import collections
import glob
import hashlib
import importlib.metadata
import io
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CFG: dict[str, Any] | None = None  # __LAUNCHER_CONFIG__  (launch.py replaces this line)
ENGINE_B64: str = ""  # __ENGINE__  (launch.py embeds engine/+server/+worker tar.gz here)

LIBTPU_FIND_LINKS = "https://storage.googleapis.com/jax-releases/libtpu_releases.html"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
# Strictly exclude reserved quick-tunnel API/update/www subdomains and trailing path characters (P0-4).
TRYCLOUDFLARE_RE = re.compile(
    r"https://(?!api\.|update\.|www\.)[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com(?![/\w.-])"
)
_PEP440_RE = re.compile(r"^[0-9][0-9A-Za-z._*+-]{0,31}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
VALID_EFFORTS = ("xhigh", "medium", "low")
VALID_PRECISIONS = ("w8a16", "bf16")
VALID_KV_DTYPES = ("bf16", "int8")
VALID_GDN_BACKENDS = ("xla", "pallas")
VALID_GDN_CHUNK_PRECS = ("highest", "default")
VALID_GDN_REC_PRECS = ("f32", "bf16")
MAX_CACHE_BUNDLE_BYTES = int(20.5 * 1e9)
MIN_TPU_HBM_BYTES = int(15.0 * 1e9)
MAX_CLOUDFLARED_BYTES = 128 * 1024 * 1024
MAX_BUNDLE_MEMBERS = 512
MAX_BUNDLE_UNPACKED_BYTES = 16 * 1024 * 1024
_MAX_NTFY_TAIL_CHARS = 2500
_MAX_TUNNEL_RESTARTS = 5

DEFAULTS: dict[str, Any] = {
    "mode": "serve",
    "weights_dataset": "",
    "weights_model": "ugvfpdcuwfnh/qwen3-8-27b/transformers/transformers-bf16/1",
    "weights_dir": "",
    "cache_dataset": "",
    "precision": "w8a16",
    "kv_dtype": "bf16",
    "max_len": 262144,
    "streams": 3,
    "sets": 4,
    "mtp": 3,
    "gdn_backend": "xla",
    "gdn_chunk_prec": "highest",
    "gdn_rec_prec": "f32",
    "prefill_buckets": [64, 128, 256, 512, 1024],
    "hbm_margin_gb": 1.50,
    "max_queue": 8,
    "max_wait_s": 90.0,
    "snap_host_gb": 48.0,
    "base_min": 512,
    "snap_min": 256,
    "keepalive_s": 15.0,
    "keepalive_min": 480,
    "reasoning_effort_default": "xhigh",
    "think_budget_default": 0,
    "served_model_name": "qwen3.8-27b",
    "api_key": "",
    "ntfy_topic": "",
    "port": 8000,
    "tunnel": True,
    "cloudflared_url": CLOUDFLARED_URL,
    "cloudflared_sha256": "",
    "skip_runtime": False,
    "verbose": False,
    "jax_version": "0.10.2",
    "libtpu_spec": "0.0.42.*",
}

T0: float = float(os.environ.get("QWEN38_T0", str(time.time())))


def log(*parts: Any) -> None:
    line = time.strftime("[%H:%M:%S] ") + " ".join(str(p) for p in parts)
    print(line, flush=True)


def elapsed_str(t0: float = T0) -> str:
    dt = max(0, int(time.time() - t0))
    return f"{dt // 60} min {dt % 60:02d} s"


def banner(step: int, total: int, title: str, note: str = "", *, t0: float = T0) -> None:
    suffix = f"   ({note})" if note else ""
    log("")
    log("=" * 70)
    log(f" STEP {step}/{total}  {title}{suffix}   [{elapsed_str(t0)} so far]")
    log("=" * 70)


def _redact_secret(text: str, secret: str) -> str:
    return text.replace(secret, "<redacted>") if secret else text


def publish_event(cfg: Mapping[str, Any], phase: str, **extra: Any) -> None:
    """Log phase transition and push sanitized event to `ntfy.sh` (NEVER leaks `api_key`)."""
    secret = str(cfg.get("api_key") or "")
    safe = {k: v for k, v in extra.items() if k != "api_key"}
    if isinstance(safe.get("tail"), str):
        tail = _redact_secret(safe["tail"], secret)
        safe["tail"] = tail[-_MAX_NTFY_TAIL_CHARS:] if len(tail) > _MAX_NTFY_TAIL_CHARS else tail
    msg_json = _redact_secret(json.dumps({"phase": phase, **safe}, sort_keys=True), secret)
    log(f"PHASE {phase}", _redact_secret(json.dumps(safe, sort_keys=True), secret) if safe else "")

    topic = str(cfg.get("ntfy_topic") or "").strip()
    if not topic:
        return
    try:
        payload = {"topic": topic, "title": f"qwen38-tpu-engine {phase}", "message": msg_json}
        req = urllib.request.Request(
            "https://ntfy.sh",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as e:  # noqa: BLE001
        log(f"   (ntfy publish failed: {e})")


_CHOICE_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("mode", ("serve", "build-cache")),
    ("precision", VALID_PRECISIONS),
    ("kv_dtype", VALID_KV_DTYPES),
    ("gdn_backend", VALID_GDN_BACKENDS),
    ("gdn_chunk_prec", VALID_GDN_CHUNK_PRECS),
    ("gdn_rec_prec", VALID_GDN_REC_PRECS),
    ("reasoning_effort_default", VALID_EFFORTS),
)


def _validate_numeric_cfg(merged: dict[str, Any]) -> None:
    merged["mtp"] = int(merged["mtp"])
    if merged["mtp"] not in (0, 3):
        raise ValueError(f"mtp must be 0 or 3, got {merged['mtp']}")

    merged["max_len"] = int(merged["max_len"])
    if merged["max_len"] <= 0 or (not merged.get("skip_runtime") and merged["max_len"] % 8192 != 0):
        raise ValueError(f"max_len must be a positive multiple of 8192 for production, got {merged['max_len']}")

    merged["streams"] = int(merged["streams"])
    if merged["streams"] < 1:
        raise ValueError(f"streams must be >= 1, got {merged['streams']}")
    merged["sets"] = max(merged["streams"], int(merged["sets"]))

    merged["keepalive_min"] = int(merged["keepalive_min"])
    if not (1 <= merged["keepalive_min"] <= 530):
        raise ValueError(f"keepalive_min must be in [1, 530], got {merged['keepalive_min']}")

    merged["port"] = int(merged["port"])
    if not (1 <= merged["port"] <= 65535):
        raise ValueError(f"port must be in [1, 65535], got {merged['port']}")

    merged["max_queue"] = int(merged["max_queue"])
    if merged["max_queue"] < 1:
        raise ValueError(f"max_queue must be >= 1, got {merged['max_queue']}")

    merged["hbm_margin_gb"] = float(merged["hbm_margin_gb"])
    if merged["hbm_margin_gb"] < 0.0:
        raise ValueError(f"hbm_margin_gb must be >= 0, got {merged['hbm_margin_gb']}")


def _validate_buckets_and_strings(merged: dict[str, Any]) -> None:
    raw_buckets = merged.get("prefill_buckets")
    if not isinstance(raw_buckets, (list, tuple)) or not raw_buckets:
        raise ValueError("prefill_buckets must be a non-empty list of positive integers")
    buckets = sorted({int(b) for b in raw_buckets})
    if buckets[0] <= 0 or buckets[-1] > merged["max_len"]:
        raise ValueError(f"prefill_buckets {buckets} must lie in [1, {merged['max_len']}]")
    merged["prefill_buckets"] = buckets

    model_name = str(merged.get("served_model_name") or "").strip()
    if not model_name:
        raise ValueError("served_model_name must be non-empty")
    merged["served_model_name"] = model_name

    sha = str(merged.get("cloudflared_sha256") or "").strip()
    if sha and not _SHA256_RE.fullmatch(sha):
        raise ValueError(f"cloudflared_sha256 must be 64 hex chars, got {sha!r}")
    merged["cloudflared_sha256"] = sha.lower()


def resolve_cfg(
    overrides: Mapping[str, Any] | None = None,
    *,
    config_file: Path | None = None,
) -> dict[str, Any]:
    """Merge defaults, injected `CFG`, optional `serve_config.json`, and validate invariants."""
    merged: dict[str, Any] = dict(DEFAULTS)
    if CFG:
        merged.update(CFG)
    if config_file is not None and config_file.is_file():
        loaded = json.loads(config_file.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"{config_file} must contain a JSON object")
        merged.update(loaded)
    if overrides:
        merged.update(overrides)

    for key, valid in _CHOICE_SPECS:
        val = str(merged[key]).strip().lower()
        if val not in valid:
            raise ValueError(f"{key} must be one of {valid}, got {val!r}")
        merged[key] = val

    _validate_numeric_cfg(merged)
    _validate_buckets_and_strings(merged)
    if merged["mode"] == "serve" and not merged.get("api_key"):
        merged["api_key"] = "sk-q38-" + secrets.token_hex(16)
    elif merged["mode"] == "build-cache":
        merged["api_key"] = ""
    return merged


# ---------------------------------------------------------------------------
# Dataset Discovery, Manifest Checks & Safe Extraction
# ---------------------------------------------------------------------------


def _is_confined_under(root: Path, cand: Path) -> bool:
    r_abs = os.path.abspath(str(root))
    c_abs = os.path.abspath(str(cand))
    try:
        return os.path.commonpath([r_abs, c_abs]) == r_abs
    except ValueError:
        return False


def find_dataset_mount(
    dataset_name: str,
    *,
    input_roots: Sequence[Path] = (Path("/kaggle/input/datasets"), Path("/kaggle/input")),
) -> Path | None:
    """Locate a mounted Kaggle dataset (`owner/slug`) strictly confined within `input_roots`."""
    name = dataset_name.strip().strip("/")
    if not name or ".." in Path(name).parts or any(c in name for c in ("*", "?", "[", "]")):
        return None
    slug = name.split("/")[-1]
    if not slug or slug in (".", ".."):
        return None

    for root in input_roots:
        for cand in (root / name, root / slug):
            if _is_confined_under(root, cand) and cand.is_dir():
                return cand
    escaped_name = glob.escape(name)
    escaped_slug = glob.escape(slug)
    for root in input_roots:
        esc_root = glob.escape(str(root))
        for pat in (f"{esc_root}/{escaped_name}", f"{esc_root}/*/{escaped_slug}", f"{esc_root}/{escaped_slug}"):
            for hit in sorted(glob.glob(pat)):
                p = Path(hit)
                if _is_confined_under(root, p) and p.is_dir():
                    return p
    return None


def find_model_mount(
    model_ref: str,
    *,
    input_roots: Sequence[Path] = (Path("/kaggle/input/models"), Path("/kaggle/input")),
) -> Path | None:
    """Locate a mounted Kaggle Model (`owner/model/framework/variation[/version]`) confined to `input_roots`."""
    ref = model_ref.strip().strip("/")
    if not ref or ".." in Path(ref).parts or any(c in ref for c in ("*", "?", "[", "]")):
        return None
    parts = ref.split("/")
    if len(parts) not in (4, 5):
        return None
    owner, model, fw, var = parts[:4]
    ver = parts[4] if len(parts) == 5 else None

    rel_cands: list[Path] = []
    fw_variants = list(dict.fromkeys((fw, fw.lower(), fw.capitalize())))
    for fw_v in fw_variants:
        if ver is not None:
            rel_cands.append(Path(owner, model, fw_v, var, ver))
            rel_cands.append(Path(model, fw_v, var, ver))
        rel_cands.append(Path(owner, model, fw_v, var))
        rel_cands.append(Path(model, fw_v, var))

    for root in input_roots:
        for rel in rel_cands:
            cand = root / rel
            if _is_confined_under(root, cand) and cand.is_dir():
                return cand
    # Case-insensitive framework fallback inside owner/model or model
    esc_owner, esc_model, esc_var = glob.escape(owner), glob.escape(model), glob.escape(var)
    tail = f"/{glob.escape(ver)}" if ver is not None else ""
    for root in input_roots:
        esc_root = glob.escape(str(root))
        for pat in (
            f"{esc_root}/{esc_owner}/{esc_model}/*/{esc_var}{tail}",
            f"{esc_root}/{esc_model}/*/{esc_var}{tail}",
        ):
            for hit in sorted(glob.glob(pat)):
                p = Path(hit)
                if _is_confined_under(root, p) and p.is_dir():
                    return p
    return None


def _is_weights_dir(p: Path) -> bool:
    if not (p / "config.json").is_file():
        return False
    return (p / "model.safetensors.index.json").is_file() or any(p.glob("*.safetensors"))


def _descend_weights_dir(mount: Path) -> Path | None:
    if _is_weights_dir(mount):
        return mount
    for child in sorted(mount.iterdir()):
        if child.is_dir() and _is_weights_dir(child):
            return child
    return None


def find_weights_dir(
    cfg: Mapping[str, Any],
    *,
    input_roots: Sequence[Path] = (
        Path("/kaggle/input/models"),
        Path("/kaggle/input/datasets"),
        Path("/kaggle/input"),
    ),
) -> Path | None:
    override = str(cfg.get("weights_dir") or "").strip()
    if override:
        p = Path(override)
        return p if _is_weights_dir(p) else None

    ds_ref = str(cfg.get("weights_dataset") or "").strip()
    if ds_ref:
        mount = find_dataset_mount(ds_ref, input_roots=input_roots)
        if mount is not None:
            found = _descend_weights_dir(mount)
            if found is not None:
                return found

    model_ref = str(cfg.get("weights_model") or "").strip()
    if model_ref:
        mount = find_model_mount(model_ref, input_roots=input_roots)
        if mount is not None:
            found = _descend_weights_dir(mount)
            if found is not None:
                return found
    return None


def _is_cache_bundle(p: Path) -> bool:
    return (p / "manifest.json").is_file() or (p / "exported").is_dir() or (p / "jax_cache").is_dir()


def find_cache_bundle(
    cfg: Mapping[str, Any],
    *,
    input_roots: Sequence[Path] = (Path("/kaggle/input/datasets"), Path("/kaggle/input")),
) -> Path | None:
    ds = str(cfg.get("cache_dataset") or "").strip()
    if not ds:
        return None
    mount = find_dataset_mount(ds, input_roots=input_roots)
    if mount is None:
        return None
    for cand in (mount / "cache_bundle", mount):
        if cand.is_dir() and _is_cache_bundle(cand):
            return cand
    for child in sorted(mount.iterdir()):
        if child.is_dir() and _is_cache_bundle(child):
            return child
    return None


def read_manifest(bundle_dir: Path | None) -> dict[str, Any] | None:
    if bundle_dir is None:
        return None
    mf = bundle_dir / "manifest.json"
    if not mf.is_file():
        return None
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def manifest_matches(manifest: Mapping[str, Any] | None, cfg: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Return `(covers_config, mismatch_reasons)` requiring non-empty `compiled_batch_sizes` (P0-3)."""
    if manifest is None:
        return False, ["manifest.json missing"]
    mismatches: list[str] = []
    for key in ("precision", "kv_dtype", "max_len", "mtp", "gdn_backend", "gdn_chunk_prec", "gdn_rec_prec"):
        if manifest.get(key) != cfg.get(key):
            mismatches.append(f"{key}: cache={manifest.get(key)!r} != req={cfg.get(key)!r}")
    if manifest.get("prefill_buckets") != list(cfg.get("prefill_buckets", [])):
        mismatches.append(
            f"prefill_buckets: cache={manifest.get('prefill_buckets')!r} != req={cfg.get('prefill_buckets')!r}"
        )
    compiled = manifest.get("compiled_batch_sizes")
    if not isinstance(compiled, list) or not compiled:
        mismatches.append("compiled_batch_sizes missing or empty")
    else:
        want = set(range(1, int(cfg["streams"]) + 1))
        if not want.issubset({int(x) for x in compiled}):
            mismatches.append(f"batch_sizes: cache={compiled!r} does not cover 1..{cfg['streams']}")
    return len(mismatches) == 0, mismatches


def _validate_tar_members(tf: tarfile.TarFile, dest_dir: Path) -> None:
    """Strict allowlist validation: only regular files/dirs, bounded count & total unpacked bytes."""
    root = os.path.abspath(str(dest_dir))
    members = tf.getmembers()
    if len(members) > MAX_BUNDLE_MEMBERS:
        raise ValueError(f"Tar archive exceeds member limit ({len(members)} > {MAX_BUNDLE_MEMBERS})")
    total_bytes = 0
    for member in members:
        if not (member.isfile() or member.isdir()):
            raise ValueError(f"Unsafe tar member type: {member.name!r}")
        if member.name.startswith("/") or ".." in Path(member.name).parts:
            raise ValueError(f"Unsafe tar member path: {member.name!r}")
        target = os.path.abspath(os.path.join(root, member.name))
        if os.path.commonpath([root, target]) != root:
            raise ValueError(f"Tar member escapes destination: {member.name!r}")
        total_bytes += max(0, int(member.size))
        if total_bytes > MAX_BUNDLE_UNPACKED_BYTES:
            raise ValueError(f"Unpacked bundle exceeds limit ({total_bytes} > {MAX_BUNDLE_UNPACKED_BYTES})")


def extract_engine_bundle(b64_data: str, dest_dir: Path) -> Path:
    """Clean `dest_dir` and safely extract `ENGINE_B64` tar.gz (`0o700`, allowlist + `filter='data'`)."""
    if not b64_data or b64_data.startswith("__"):
        raise ValueError("ENGINE_B64 is empty")
    raw = base64.b64decode(b64_data)
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dest_dir, 0o700)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        _validate_tar_members(tf, dest_dir)
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest_dir, filter="data")
        else:
            tf.extractall(dest_dir)
    for req_file in ("engine/__init__.py", "server/__init__.py", "qwen38_kaggle_worker.py"):
        if not (dest_dir / req_file).is_file():
            raise ValueError(f"Extracted bundle missing required file: {req_file}")
    return dest_dir


def _chmod_tree_writable(root: Path) -> None:
    os.chmod(root, 0o700)
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o700)
        for d in dirnames:
            os.chmod(os.path.join(dirpath, d), 0o700)
        for f in filenames:
            os.chmod(os.path.join(dirpath, f), 0o600)


def prepare_jax_cache(mode: str, bundle_dir: Path | None, jax_cache_dir: Path) -> bool:
    """Initialize `/tmp/jax_cache` BEFORE spawning the JAX worker (disk-space checked in `serve`)."""
    if jax_cache_dir.exists():
        shutil.rmtree(jax_cache_dir)
    if mode == "serve" and bundle_dir is not None and (bundle_dir / "jax_cache").is_dir():
        src = bundle_dir / "jax_cache"
        need = _dir_size_bytes(src)
        jax_cache_dir.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(jax_cache_dir.parent).free
        if need + 256 * 1024 * 1024 > free:
            log(f"   skipping jax_cache copy: need {need / 1e9:.2f} GB, free {free / 1e9:.2f} GB")
        else:
            shutil.copytree(src, jax_cache_dir)
            _chmod_tree_writable(jax_cache_dir)
            return True
    jax_cache_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(jax_cache_dir, 0o700)
    return False


# ---------------------------------------------------------------------------
# Pre-Flight Checks, Pure-JAX Venv Bootstrap & Subprocess Environment
# ---------------------------------------------------------------------------


def parse_tpu_check_output(output: str) -> tuple[str, str]:
    """Classify subprocess `TPU_CHECK` output into `('ok' | 'fail' | 'inconclusive', detail)`."""
    m = re.search(r"TPU_CHECK\s+(\d+)\s+(\S+)\s+(-?\d+)\s*(.*)", output)
    if m is None:
        return "inconclusive", "Base image jax did not emit TPU_CHECK marker"
    n = int(m.group(1))
    platform = m.group(2)
    bytes_limit = int(m.group(3))
    rest = m.group(4).strip()
    if n == 8 and platform == "tpu":
        if bytes_limit > 0 and bytes_limit < MIN_TPU_HBM_BYTES:
            return "fail", f"TPU chip-0 bytes_limit={bytes_limit / 1e9:.2f} GB < 15.0 GB ({rest})"
        lim_s = f", limit={bytes_limit / 1e9:.2f} GB" if bytes_limit > 0 else ""
        return "ok", f"8 TPU chips ({rest}{lim_s})"
    if n == 0 and not re.search(
        r"jellyfish|TPU initialization failed|initialize backend 'tpu'|No TPU|vfio", rest, re.I
    ):
        return "inconclusive", rest[:180]
    return "fail", f"jax sees {n} {platform} device(s) ({rest[:180]})"


def run_preflight(cfg: Mapping[str, Any]) -> Path:
    """Validate mounted weights, Internet access, and TPU availability in an ephemeral subprocess."""
    weights = find_weights_dir(cfg)
    if weights is None:
        src_desc = cfg.get("weights_dataset") or cfg.get("weights_model") or "<unset>"
        fail(
            cfg,
            "datasets",
            f"Weights source {src_desc!r} not mounted (expected config.json + safetensors). "
            "Attach a valid Kaggle Model (--weights-model) or Dataset (--weights-dataset) and retry.",
        )

    try:
        with urllib.request.urlopen("https://pypi.org/simple/pip/", timeout=20) as r:
            r.read(1)
    except Exception as e:  # noqa: BLE001
        fail(
            cfg,
            "no-internet",
            f"No Internet access in this Kaggle session ({str(e)[:140]}). "
            "Enable Internet in Session Options (requires phone-verified Kaggle account).",
        )

    check_code = (
        "import jax\n"
        "try:\n"
        "    d = jax.devices()\n"
        "    st = (d[0].memory_stats() or {}) if d else {}\n"
        "    lim = int(st.get('bytes_limit', -1))\n"
        "    kind = getattr(d[0], 'device_kind', '') if d else ''\n"
        "    print('TPU_CHECK', len(d), d[0].platform if d else 'none', lim, kind)\n"
        "except Exception as e:\n"
        "    print('TPU_CHECK 0 none -1', str(e).replace(chr(10), ' ')[:200])\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", check_code], capture_output=True, text=True, timeout=180)
        status, detail = parse_tpu_check_output((r.stdout or "") + "\n" + (r.stderr or ""))
    except Exception as e:  # noqa: BLE001
        status, detail = "inconclusive", str(e)

    if status == "fail":
        fail(cfg, "no-tpu", f"Session has no working TPU v5e-8: {detail}. Stop the session and launch again.")
    if status == "ok":
        log(f"   pre-flight OK: weights={weights}, Internet ON, {detail}")
    else:
        log(f"   pre-flight TPU base-image check inconclusive ({detail}); strict check will run inside /tmp/venv")
    return weights


def _valid_pep440(val: Any) -> str | None:
    if isinstance(val, str) and val not in ("", "none") and _PEP440_RE.fullmatch(val):
        return val
    return None


def resolve_install_specs(
    cfg: Mapping[str, Any],
    manifest: Mapping[str, Any] | None = None,
) -> tuple[list[str], str | None]:
    """Single source of truth for pure-JAX runtime packages shared by `uv` and `pip` fallback."""
    jax_ver = _valid_pep440(cfg.get("jax_version")) or "0.10.2"
    libtpu_ver = _valid_pep440(cfg.get("libtpu_spec")) or "0.0.42.*"
    exclude_newer: str | None = None
    if manifest:
        pkgs = manifest.get("packages")
        if isinstance(pkgs, Mapping):
            m_jax = _valid_pep440(pkgs.get("jax"))
            m_tpu = _valid_pep440(pkgs.get("libtpu"))
            if m_jax:
                jax_ver = m_jax
            if m_tpu:
                libtpu_ver = m_tpu
        built = manifest.get("built")
        if isinstance(built, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", built):
            exclude_newer = f"{built}T23:59:59Z"

    specs = [
        f"jax[tpu]=={jax_ver}",
        f"libtpu=={libtpu_ver}",
        "numpy>=2.0,<3",
        "ml_dtypes>=0.5,<1",
        "flatbuffers>=24.0,<28",
        "tokenizers>=0.21,<1",
        "jinja2>=3.1.6,<4",
    ]
    return specs, exclude_newer


def build_uv_install_args(
    py_path: str,
    cfg: Mapping[str, Any],
    manifest: Mapping[str, Any] | None = None,
    *,
    use_exclude_newer: bool = True,
) -> list[str]:
    """Construct pure-JAX `uv pip install` arguments pinned to `manifest` when available."""
    specs, exclude_newer = resolve_install_specs(cfg, manifest)
    pin_flags = ["--exclude-newer", exclude_newer] if (use_exclude_newer and exclude_newer) else []
    return ["pip", "install", "--python", py_path, "--find-links", LIBTPU_FIND_LINKS, *pin_flags, *specs]


def _run_cmd(cmd: Sequence[str], tag: str, *, verbose: bool = False, timeout: float = 600.0) -> int:
    t = time.time()
    try:
        r = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"   [{tag}] timed out after {timeout:.0f}s")
        return 124
    tail = ((r.stderr or "") + "\n" + (r.stdout or "")).strip()[-300:]
    if r.returncode != 0 or verbose:
        log(f"   [{tag}] rc={r.returncode} ({time.time() - t:.1f}s)" + (f" | {tail}" if tail else ""))
    else:
        log(f"   [{tag}] OK ({time.time() - t:.1f}s)")
    return r.returncode


def _find_or_install_uv(verbose: bool) -> list[str] | None:
    uv_exe = shutil.which("uv")
    if uv_exe:
        return [uv_exe]
    for extra in ([], ["--break-system-packages"]):
        if _run_cmd([sys.executable, "-m", "pip", "install", "-q", *extra, "uv>=0.6,<1"], "pip-uv", verbose=verbose) == 0:
            return [sys.executable, "-m", "uv"]
    return None


def install_pure_venv(venv_dir: Path, cfg: Mapping[str, Any], manifest: Mapping[str, Any] | None) -> Path:
    """Create `/tmp/venv` with pure-JAX production dependencies (retry without `--exclude-newer` + pinned pip)."""
    shutil.rmtree(venv_dir, ignore_errors=True)
    py_bin = venv_dir / "bin" / "python"
    verbose = bool(cfg.get("verbose"))

    uv_cmd = _find_or_install_uv(verbose)
    # pyproject.toml requires Python >=3.12,<3.14 (also required by numpy 2.5.x).
    py_target = sys.executable if (3, 12) <= sys.version_info[:2] < (3, 14) else "3.12"
    if uv_cmd is not None:
        if _run_cmd([*uv_cmd, "venv", str(venv_dir), "--python", py_target, "-q"], "uv-venv", verbose=verbose) == 0:
            args_pinned = build_uv_install_args(str(py_bin), cfg, manifest, use_exclude_newer=True)
            if _run_cmd([*uv_cmd, *args_pinned], "uv-install", verbose=verbose) == 0:
                return py_bin
            # Retry without --exclude-newer if GCS --find-links wheels lack PEP 700 upload-time metadata (P1-1).
            if "--exclude-newer" in args_pinned:
                log("   uv-install with --exclude-newer failed; retrying with explicit manifest package pins")
                args_retry = build_uv_install_args(str(py_bin), cfg, manifest, use_exclude_newer=False)
                if _run_cmd([*uv_cmd, *args_retry], "uv-install-retry", verbose=verbose) == 0:
                    return py_bin

    log("   uv unavailable or failed; falling back to stdlib venv + manifest-pinned pip")
    shutil.rmtree(venv_dir, ignore_errors=True)
    if _run_cmd([sys.executable, "-m", "venv", str(venv_dir)], "stdlib-venv", verbose=verbose) != 0:
        fail(cfg, "runtime", "Failed to create /tmp/venv with both uv and stdlib venv")
    specs, _ = resolve_install_specs(cfg, manifest)
    if _run_cmd([str(py_bin), "-m", "pip", "install", "-q", "-f", LIBTPU_FIND_LINKS, *specs], "pip-install", verbose=verbose) != 0:
        fail(cfg, "runtime", "Failed to install pure-JAX dependencies into /tmp/venv")
    return py_bin


def build_worker_env(
    app_dir: Path,
    jax_cache_dir: Path,
    t0: float,
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build sanitized worker subprocess environment (strips stale `TPU_LIBRARY_PATH`)."""
    env = dict(os.environ if base_env is None else base_env)
    env.pop("TPU_LIBRARY_PATH", None)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{app_dir}:{prev_pp}" if prev_pp else str(app_dir)
    env["JAX_COMPILATION_CACHE_DIR"] = str(jax_cache_dir)
    env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    env["JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES"] = "-1"
    env["HF_HOME"] = "/tmp/hf"
    env["QWEN38_T0"] = f"{t0:.3f}"
    return env


def write_runtime_cfg(cfg: Mapping[str, Any], path: Path) -> None:
    """Atomically write runtime config JSON with mode `0o600` (keeps `api_key` off argv/env)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(dict(cfg), f)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block HTTPS -> HTTP downgrade redirects when downloading external binaries (SEC-002)."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        parsed = urllib.parse.urlsplit(newurl)
        if parsed.scheme.lower() != "https":
            raise urllib.error.URLError(f"Refusing non-HTTPS redirect to {parsed.scheme!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_cloudflared_binary(path: Path, *, expected_sha256: str = "") -> bool:
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"\x7fELF":
                return False
        if expected_sha256:
            if sha256_file(path).lower() != expected_sha256.lower():
                log("   cloudflared SHA-256 mismatch; rejecting binary before execution")
                return False
        r = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=15)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def _atomic_copy_exec(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{secrets.token_hex(4)}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700)
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out, length=65536)
        os.chmod(tmp, 0o700)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def ensure_cloudflared(
    dest: Path,
    bundle_dir: Path | None,
    *,
    download_url: str = CLOUDFLARED_URL,
    expected_sha256: str = "",
) -> Path | None:
    """Restore `cloudflared` from `cache_bundle` or download via HTTPS-only bounded stream + SHA-256 check."""
    if bundle_dir is not None and (bundle_dir / "cloudflared").is_file():
        _atomic_copy_exec(bundle_dir / "cloudflared", dest)
        if _verify_cloudflared_binary(dest, expected_sha256=expected_sha256):
            log("   cloudflared restored and verified from cache_bundle")
            return dest
        dest.unlink(missing_ok=True)

    if dest.is_file():
        if _verify_cloudflared_binary(dest, expected_sha256=expected_sha256):
            return dest
        dest.unlink(missing_ok=True)

    if urllib.parse.urlsplit(download_url).scheme.lower() != "https":
        log("   refusing non-HTTPS cloudflared download URL")
        return None

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".cloudflared.{secrets.token_hex(4)}.tmp"
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    try:
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700)
        total = 0
        with os.fdopen(fd, "wb") as out, opener.open(download_url, timeout=60) as resp:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_CLOUDFLARED_BYTES:
                    raise ValueError(f"cloudflared download exceeded {MAX_CLOUDFLARED_BYTES} bytes")
                out.write(chunk)
        os.chmod(tmp, 0o700)
        if not _verify_cloudflared_binary(tmp, expected_sha256=expected_sha256):
            tmp.unlink(missing_ok=True)
            log("   cloudflared download failed binary/integrity verification")
            return None
        os.replace(tmp, dest)
        log("   cloudflared downloaded and verified")
        return dest
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        log(f"   cloudflared download failed: {e}")
        return None


def fail(cfg: Mapping[str, Any], step: str, msg: str) -> None:
    log(f"   FATAL [{step}]: {msg}")
    publish_event(cfg, "failed", step=step, tail=msg)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Cloudflare Tunnel Manager (Serialized Start, Non-Clobbering Heal, Zero Leaks)
# ---------------------------------------------------------------------------


class TunnelManager:
    """Thread-safe `cloudflared` quick-tunnel manager with bounded drain, HTTP/2 fallback & clean teardown."""

    def __init__(
        self,
        binary: Path,
        port: int,
        *,
        shutdown_ev: threading.Event | None = None,
        log_fn: Any = log,
    ) -> None:
        self.binary = binary
        self.port = int(port)
        self.log = log_fn
        self._shutdown_ev = shutdown_ev if shutdown_ev is not None else threading.Event()
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._closed: bool = False
        self._proc: subprocess.Popen[str] | None = None
        self._recent_lines: collections.deque[str] = collections.deque(maxlen=200)
        self.url: str | None = None

    def _reap_proc(self, proc: subprocess.Popen[str]) -> None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except ProcessLookupError:
            return
        except Exception as e:  # noqa: BLE001
            self.log(f"   tunnel terminate escalated to kill ({type(e).__name__}: {e})")
            try:
                proc.kill()
                proc.wait(timeout=5)
            except ProcessLookupError:
                return
            except Exception as e2:  # noqa: BLE001
                self.log(f"   tunnel kill/wait failed ({type(e2).__name__}: {e2})")

    def _terminate_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self.url = None
        if proc is not None:
            self._reap_proc(proc)

    def stop(self) -> None:
        self._shutdown_ev.set()
        with self._lock:
            self._closed = True
            self._terminate_locked()

    def current_url(self) -> str | None:
        with self._lock:
            return self.url

    def is_alive(self) -> bool:
        with self._lock:
            return not self._closed and self._proc is not None and self._proc.poll() is None

    def _drain_stdout(self, proc: subprocess.Popen[str], ev: threading.Event, holder: list[str]) -> None:
        pipe = proc.stdout
        if pipe is None:
            return
        try:
            while True:
                raw = pipe.readline(8192)
                if not raw:
                    break
                ln = raw.rstrip()
                self._recent_lines.append(ln)
                if not holder:
                    m = TRYCLOUDFLARE_RE.search(ln)
                    if m:
                        holder.append(m.group(0))
                        ev.set()
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    def _attempt_once(self, idx: int, wait_s: float) -> tuple[subprocess.Popen[str] | None, str | None]:
        cmd = [str(self.binary), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"]
        if idx >= 1:
            cmd.extend(["--protocol", "http2"])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        found_ev = threading.Event()
        found_url: list[str] = []
        threading.Thread(target=self._drain_stdout, args=(proc, found_ev, found_url), daemon=True).start()

        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline and not self._shutdown_ev.is_set():
            if found_ev.wait(timeout=0.5):
                if proc.poll() is None and found_url:
                    return proc, found_url[0]
                break
            if proc.poll() is not None:
                break

        self._reap_proc(proc)
        return None, None

    def start(self, *, attempts: int = 3, wait_s: float = 90.0) -> str | None:
        """Open a quick tunnel serialized under `_start_lock` (never stores orphan after `stop()`)."""
        with self._start_lock:
            for idx in range(attempts):
                if self._closed or self._shutdown_ev.is_set():
                    return None
                proc, url = self._attempt_once(idx, wait_s)
                if proc is not None and url is not None:
                    with self._lock:
                        if self._closed or self._shutdown_ev.is_set():
                            self._reap_proc(proc)
                            return None
                        self._terminate_locked()
                        self._proc = proc
                        self.url = url
                    return url
                self.log(f"   tunnel attempt {idx + 1}/{attempts} failed; retrying")
        return None

    def probe_and_heal(
        self,
        cfg: Mapping[str, Any],
        *,
        wait_s: float = 180.0,
        poll_s: float = 10.0,
    ) -> str | None:
        """Verify DNS + `/health` on current URL; wakes on `shutdown_ev` and never clobbers a newer URL."""
        target = self.current_url()
        if not target:
            return None
        host = target.split("://", 1)[1].split("/", 1)[0]
        deadline = time.monotonic() + wait_s
        last_err = ""
        while time.monotonic() < deadline:
            if self._closed or self._shutdown_ev.is_set() or self.current_url() != target:
                return None
            try:
                socket.getaddrinfo(host, 443)
                with urllib.request.urlopen(f"{target}/health", timeout=10) as r:
                    if r.status == 200:
                        self.log(f"   tunnel reachable externally: {target}")
                        return target
                    last_err = f"HTTP {r.status}"
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
            if self._shutdown_ev.wait(timeout=poll_s):
                return None

        if self._closed or self._shutdown_ev.is_set() or self.current_url() != target:
            return None
        self.log(f"   tunnel {target} unreachable after {wait_s:.0f}s ({last_err}); opening replacement tunnel")
        new_url = self.start(attempts=2, wait_s=60.0)
        if new_url:
            publish_event(cfg, "tunnel-url", endpoint=new_url)
            self.log(f"   replacement tunnel URL: {new_url}")
        else:
            publish_event(cfg, "tunnel-failed", note=f"local server still running on 127.0.0.1:{self.port}")
        return new_url


# ---------------------------------------------------------------------------
# Worker Helpers (Imported Lazily ONLY Inside `/tmp/venv` or `skip_runtime`)
# ---------------------------------------------------------------------------


def parse_eos_token_ids(weights_dir: Path, tok: Any) -> list[int]:
    """Collect EOS/stop token IDs polymorphically (`int | list[int]`) from HF configs + tokenizer."""
    ids: set[int] = set()
    for fname in ("generation_config.json", "config.json"):
        p = weights_dir / fname
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        sources = [data] + ([data["text_config"]] if isinstance(data.get("text_config"), Mapping) else [])
        for src in sources:
            raw = src.get("eos_token_id")
            if isinstance(raw, int) and not isinstance(raw, bool):
                ids.add(raw)
            elif isinstance(raw, list):
                ids.update(item for item in raw if isinstance(item, int) and not isinstance(item, bool))
    for marker in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.token_to_id(marker)
        if tid is not None:
            ids.add(int(tid))
    return sorted(ids)


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    if path.is_dir():
        for root, _, files in os.walk(path):
            for f in files:
                fp = os.path.join(root, f)
                if not os.path.islink(fp):
                    total += os.path.getsize(fp)
    return total


def copy_cache_bundle(
    exported_dir: Path,
    jax_cache_dir: Path,
    cloudflared_bin: Path | None,
    manifest: Mapping[str, Any],
    out_dir: Path,
    *,
    max_bytes: int = MAX_CACHE_BUNDLE_BYTES,
) -> int:
    """Atomically assemble `/kaggle/working/cache_bundle` after verifying size & free disk budget."""
    safe_manifest = {k: v for k, v in manifest.items() if k != "api_key"}
    total = _dir_size_bytes(exported_dir) + _dir_size_bytes(jax_cache_dir)
    if cloudflared_bin is not None and cloudflared_bin.is_file():
        total += cloudflared_bin.stat().st_size

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    disk_free = shutil.disk_usage(out_dir.parent).free
    budget = min(int(max_bytes), max(0, disk_free - 512 * 1024 * 1024))
    if total > budget:
        raise RuntimeError(
            f"cache_bundle size ({total / 1e9:.2f} GB) exceeds budget ({budget / 1e9:.2f} GB, "
            f"free={disk_free / 1e9:.2f} GB)"
        )

    staging = out_dir.parent / f".{out_dir.name}.staging.{secrets.token_hex(4)}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        if exported_dir.is_dir():
            shutil.copytree(exported_dir, staging / "exported")
        if jax_cache_dir.is_dir():
            shutil.copytree(jax_cache_dir, staging / "jax_cache")
        if cloudflared_bin is not None and cloudflared_bin.is_file():
            shutil.copy2(cloudflared_bin, staging / "cloudflared")
            (staging / "cloudflared").chmod(0o755)
        (staging / "manifest.json").write_text(json.dumps(safe_manifest, indent=2, sort_keys=True), encoding="utf-8")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.replace(staging, out_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return total


def _installed_pkg_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in ("jax", "jaxlib", "libtpu", "numpy", "ml_dtypes", "flatbuffers", "tokenizers", "jinja2"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "none"
    return out


def _loopback_self_test(port: int, api_key: str, model_name: str) -> None:
    """Verify auth enforcement, `/health`, OpenAI chat, and Anthropic messages on loopback."""
    base = f"http://127.0.0.1:{port}"
    with urllib.request.urlopen(f"{base}/health", timeout=30) as r:
        health = json.loads(r.read().decode("utf-8"))
        log(f"   self-test /health: status={health.get('status')} hbm_free_gb={health.get('hbm_free_gb')}")

    if api_key:
        try:
            with urllib.request.urlopen(f"{base}/v1/models", timeout=15):
                raise RuntimeError("Expected 401 on unauthenticated /v1/models")
        except urllib.error.HTTPError as e:
            code = e.code
            e.close()
            if code != 401:
                raise RuntimeError(f"Expected 401 on /v1/models, got {code}") from e

    hdr_oa = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "enable_thinking": False,
            }
        ).encode("utf-8"),
        headers=hdr_oa,
    )
    t_req = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read().decode("utf-8"))
    dt = max(1e-3, time.perf_counter() - t_req)
    toks = int(res.get("usage", {}).get("completion_tokens", 0))
    txt = str(res["choices"][0]["message"].get("content", ""))[:80]
    log(f"   self-test openai: {txt!r} ({toks} tok in {dt:.2f}s)")

    hdr_an = {"Content-Type": "application/json", "x-api-key": api_key}
    req_an = urllib.request.Request(
        f"{base}/v1/messages",
        data=json.dumps(
            {
                "model": model_name,
                "messages": [{"role": "user", "content": "Say hello."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
            }
        ).encode("utf-8"),
        headers=hdr_an,
    )
    with urllib.request.urlopen(req_an, timeout=300) as r:
        res_an = json.loads(r.read().decode("utf-8"))
    log(f"   self-test anthropic: stop_reason={res_an.get('stop_reason')} usage={res_an.get('usage')}")


def _compiled_batch_sizes_of(eng: Any, policy: Any) -> list[int]:
    """Inspect real compiled batch sizes from `eng._programs` (accurate even when `--mtp 0` + HBM cap)."""
    progs = getattr(eng, "_programs", {})
    decode_sizes = sorted(
        int(k[1])
        for k in progs
        if isinstance(k, tuple) and len(k) == 2 and k[0] == "decode_block_rows"
    )
    if getattr(eng, "has_mtp", False) and policy is not None and policy.costs:
        mtp_sizes = {int(b) for b in policy.costs}
        if decode_sizes:
            return sorted(set(decode_sizes) & mtp_sizes)
        return sorted(mtp_sizes)
    return decode_sizes


def _build_manifest(
    cfg: Mapping[str, Any],
    *,
    compiled_batch_sizes: Sequence[int],
    mtp_costs: Mapping[int, tuple[float, float]],
    aot_tag: str,
    aot_summary: str,
    cloudflared_sha256: str = "",
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "packages": _installed_pkg_versions(),
        "aot_tag": aot_tag,
        "aot_summary": aot_summary,
        "cloudflared_sha256": cloudflared_sha256,
        "precision": cfg["precision"],
        "kv_dtype": cfg["kv_dtype"],
        "max_len": int(cfg["max_len"]),
        "streams": int(cfg["streams"]),
        "compiled_batch_sizes": [int(b) for b in compiled_batch_sizes],
        "mtp": int(cfg["mtp"]),
        "mtp_costs": {str(k): [round(v[0], 3), round(v[1], 3)] for k, v in mtp_costs.items()},
        "gdn_backend": cfg["gdn_backend"],
        "gdn_chunk_prec": cfg["gdn_chunk_prec"],
        "gdn_rec_prec": cfg["gdn_rec_prec"],
        "prefill_buckets": [int(b) for b in cfg["prefill_buckets"]],
    }


def _check_worker_tpu(cfg: Mapping[str, Any]) -> Any:
    import jax

    devices = jax.devices()
    if len(devices) != 8:
        fail(cfg, "no-tpu", f"Expected 8 devices inside worker, got {len(devices)}")
    d0 = devices[0]
    if not cfg.get("skip_runtime"):
        if d0.platform != "tpu":
            fail(cfg, "no-tpu", f"Expected TPU platform inside worker, got {d0.platform!r}")
        stats = d0.memory_stats() or {}
        lim = int(stats.get("bytes_limit", 0))
        if lim < MIN_TPU_HBM_BYTES:
            fail(cfg, "no-tpu", f"TPU chip-0 bytes_limit={lim / 1e9:.2f} GB < 15.0 GB")
    return d0


def run_worker(cfg: dict[str, Any]) -> int:
    """Execute inside pure-JAX `/tmp/venv` (or local `skip_runtime`): load, compile, build-cache or serve."""
    t0 = float(os.environ.get("QWEN38_T0", str(T0)))
    mode = cfg["mode"]
    work_dir = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/tmp")
    exported_dir = Path("/tmp/exported")
    jax_cache_dir = Path(os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache"))
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    cloudflared_bin = Path("/tmp/cloudflared")

    d0 = _check_worker_tpu(cfg)

    import engine.aot as aot
    from engine.config import Cfg
    from engine.engine import Qwen38Engine, make_mesh
    from engine.scheduler import MtpPolicy, Scheduler, free_gb_chip0, make_system_end_fn
    from engine.weights import load_weights
    from server.parsers import ChatTemplateRenderer, TokenizerAdapter

    bundle_dir = find_cache_bundle(cfg) if mode == "serve" else None
    mount_exported = (bundle_dir / "exported") if (bundle_dir is not None and (bundle_dir / "exported").is_dir()) else None
    if mode == "build-cache":
        shutil.rmtree(exported_dir, ignore_errors=True)
    exported_dir.mkdir(parents=True, exist_ok=True)

    eng_holder: dict[str, Any] = {}
    aot.configure(
        write_dir=exported_dir,
        read_dirs=(mount_exported,) if mount_exported is not None else (),
        context=lambda: aot.engine_context(eng_holder["eng"]),
        log=log,
    )

    banner(2, 6, "Weights", f"{cfg['precision']} / KV {cfg['kv_dtype']} / MTP={cfg['mtp']}", t0=t0)
    weights_dir = find_weights_dir(cfg)
    if weights_dir is None:
        fail(cfg, "datasets", "Weights directory not found inside worker")

    t_load = time.time()
    publish_event(cfg, "loading", precision=cfg["precision"], kv_dtype=cfg["kv_dtype"])
    has_mtp = int(cfg["mtp"]) > 0
    model_cfg = Cfg.from_hf_config(
        weights_dir,
        weight_dtype=cfg["precision"],
        kv_dtype=cfg["kv_dtype"],
        max_len=int(cfg["max_len"]),
        gdn_backend=cfg["gdn_backend"],
        gdn_chunk_prec=cfg["gdn_chunk_prec"],
        gdn_rec_prec=cfg["gdn_rec_prec"],
        num_nextn_predict_layers=1 if has_mtp else 0,
    )
    mesh = make_mesh(shape=(4, 2))
    params, specs = load_weights(weights_dir, model_cfg, mesh=mesh, load_mtp=has_mtp)
    eng = Qwen38Engine(model_cfg, params, specs, mesh, jit_wrapper=aot.jit)
    eng_holder["eng"] = eng
    free_after_load = free_gb_chip0(d0)
    log(f"   weights loaded in {(time.time() - t_load) / 60:.1f} min; free chip-0 HBM={free_after_load:.2f} GB")
    publish_event(
        cfg,
        "loaded",
        minutes=round((time.time() - t_load) / 60, 1),
        hbm_free_gb=round(free_after_load, 2) if free_after_load != float("inf") else None,
    )

    tok = TokenizerAdapter.from_file(weights_dir)
    renderer = ChatTemplateRenderer.from_model_dir(
        weights_dir, reasoning_effort_default=cfg["reasoning_effort_default"]
    )
    stop_ids = parse_eos_token_ids(weights_dir, tok)
    sys_end_fn = make_system_end_fn(tok.encode_ids, base_min=int(cfg["base_min"]))
    policy = MtpPolicy() if has_mtp else None

    sched = Scheduler(
        eng,
        stop_ids=stop_ids,
        max_streams=int(cfg["streams"]),
        max_sets=int(cfg["sets"]),
        max_queue=int(cfg["max_queue"]),
        max_wait_s=float(cfg["max_wait_s"]),
        hbm_margin_gb=float(cfg["hbm_margin_gb"]),
        prefill_buckets=tuple(int(b) for b in cfg["prefill_buckets"]),
        system_end=sys_end_fn,
        snap_host_gb=float(cfg["snap_host_gb"]),
        base_min=int(cfg["base_min"]),
        snap_min=int(cfg["snap_min"]),
        spec=policy,
        log=log,
    )

    banner(3, 6, "Warm-up & AOT", f"streams=1..{cfg['streams']} buckets={cfg['prefill_buckets']}", t0=t0)
    t_warm = time.time()
    sched.warmup(
        batch_sizes=tuple(range(1, int(cfg["streams"]) + 1)),
        with_snapstore=True,
        calibrate_mtp=has_mtp,
    )
    aot_sum = aot.summary()
    log(f"   warm-up complete in {(time.time() - t_warm) / 60:.1f} min | AOT: {aot_sum}")
    publish_event(cfg, "warmed", minutes=round((time.time() - t_warm) / 60, 1), aot=aot_sum)

    if mode == "build-cache":
        return _finish_build_cache(cfg, aot, policy, exported_dir, jax_cache_dir, cloudflared_bin, work_dir, sched)

    return _run_serve_loop(cfg, sched, tok, renderer, stop_ids, cloudflared_bin, bundle_dir, t0)


def _finish_build_cache(
    cfg: Mapping[str, Any],
    aot: Any,
    policy: Any,
    exported_dir: Path,
    jax_cache_dir: Path,
    cloudflared_bin: Path,
    work_dir: Path,
    sched: Any,
) -> int:
    stats = dict(aot.STORE.stats)
    compiled_sizes = _compiled_batch_sizes_of(sched.eng, policy)
    if int(stats.get("exported", 0)) <= 0 or int(stats.get("failed", 0)) != 0 or int(stats.get("traced", 0)) != 0:
        fail(cfg, "build-cache", f"AOT export verification failed: {aot.summary()}")
    if not compiled_sizes:
        fail(cfg, "build-cache", "No decode batch sizes were compiled during warmup")
    if int(cfg["mtp"]) > 0 and not getattr(sched.eng, "has_mtp", False):
        fail(cfg, "build-cache", "Requested --mtp 3 but loaded weights have no MTP layer")
    if not jax_cache_dir.is_dir() or not any(jax_cache_dir.iterdir()):
        fail(cfg, "build-cache", f"XLA compilation cache dir {jax_cache_dir} is empty")

    cf_sha = sha256_file(cloudflared_bin) if cloudflared_bin.is_file() else ""
    manifest = _build_manifest(
        cfg,
        compiled_batch_sizes=compiled_sizes,
        mtp_costs=policy.costs if policy is not None else {},
        aot_tag=aot.STORE.tag,
        aot_summary=aot.summary(),
        cloudflared_sha256=cf_sha,
    )
    out_dir = work_dir / "cache_bundle"
    total_bytes = copy_cache_bundle(
        exported_dir,
        jax_cache_dir,
        cloudflared_bin if cloudflared_bin.is_file() else None,
        manifest,
        out_dir,
    )
    log(f"   cache_bundle written to {out_dir} ({total_bytes / 1e9:.2f} GB, batches={compiled_sizes})")
    publish_event(cfg, "cache-built", size_gb=round(total_bytes / 1e9, 2), aot=aot.summary())
    sched.stop(timeout=30.0)
    return 0


def _start_tunnel_or_fail(
    cfg: Mapping[str, Any],
    cloudflared_bin: Path,
    bundle_dir: Path | None,
    shutdown_ev: threading.Event,
) -> tuple[TunnelManager | None, str]:
    endpoint = f"http://127.0.0.1:{cfg['port']}"
    if not cfg.get("tunnel"):
        return None, endpoint

    manifest = read_manifest(bundle_dir)
    expected_sha = str(cfg.get("cloudflared_sha256") or (manifest.get("cloudflared_sha256") if manifest else "") or "")
    if not cloudflared_bin.is_file():
        ensure_cloudflared(
            cloudflared_bin,
            bundle_dir,
            download_url=str(cfg.get("cloudflared_url", CLOUDFLARED_URL)),
            expected_sha256=expected_sha,
        )
    if not cloudflared_bin.is_file():
        fail(cfg, "tunnel", "cloudflared binary unavailable; aborting instead of burning TPU quota on localhost")

    tunnel = TunnelManager(cloudflared_bin, int(cfg["port"]), shutdown_ev=shutdown_ev, log_fn=log)
    url = tunnel.start(attempts=3, wait_s=90.0)
    if not url:
        tunnel.stop()
        fail(cfg, "tunnel", "Failed to establish cloudflared quick tunnel after 3 attempts")

    publish_event(cfg, "tunnel-url", endpoint=url)
    threading.Thread(target=tunnel.probe_and_heal, args=(cfg,), kwargs={"wait_s": 180.0}, daemon=True).start()
    return tunnel, url


def _keepalive_watch_loop(
    cfg: Mapping[str, Any],
    sched: Any,
    ctx: Any,
    tunnel: TunnelManager | None,
    endpoint: str,
    shutdown_ev: threading.Event,
    t0: float,
) -> int:
    deadline_wall = t0 + float(cfg["keepalive_min"]) * 60.0
    next_hb = time.monotonic() + 600.0
    restart_failures = 0

    while not shutdown_ev.is_set() and time.time() < deadline_wall:
        shutdown_ev.wait(timeout=15.0)
        if shutdown_ev.is_set():
            log("   shutdown signal received; exiting keepalive loop cleanly")
            return 0
        if sched.thread is not None and not sched.thread.is_alive():
            publish_event(cfg, "stopped", cause="scheduler thread exited unexpectedly")
            return 1
        if tunnel is not None and not tunnel.is_alive():
            log("   cloudflared exited unexpectedly; restarting tunnel")
            new_url = tunnel.start(attempts=2, wait_s=60.0)
            if new_url:
                endpoint = new_url
                restart_failures = 0
                publish_event(cfg, "tunnel-url", endpoint=new_url)
            else:
                restart_failures += 1
                if restart_failures >= _MAX_TUNNEL_RESTARTS:
                    publish_event(cfg, "failed", step="tunnel", tail="cloudflared restart cap reached; exiting")
                    return 1
        if time.monotonic() >= next_hb:
            next_hb = time.monotonic() + 600.0
            st_snap = ctx.snapshot_stats()
            publish_event(
                cfg,
                "heartbeat",
                up_min=int((time.time() - t0) / 60),
                endpoint=(tunnel.current_url() if tunnel else None) or endpoint,
                requests=st_snap.get("requests", 0),
            )

    publish_event(cfg, "auto-shutdown", served_min=int((time.time() - t0) / 60))
    return 0


def _run_serve_loop(
    cfg: Mapping[str, Any],
    sched: Any,
    tok: Any,
    renderer: Any,
    stop_ids: Sequence[int],
    cloudflared_bin: Path,
    bundle_dir: Path | None,
    t0: float,
) -> int:
    from server.api import ServerContext, create_server

    banner(4, 6, "HTTP Server", f"127.0.0.1:{cfg['port']}", t0=t0)
    default_budget = int(cfg.get("think_budget_default") or 0) or None
    ctx = ServerContext(
        sched,
        tok,
        renderer,
        model_name=str(cfg["served_model_name"]),
        api_key=str(cfg["api_key"]),
        stop_ids=stop_ids,
        default_think_budget=default_budget,
        keepalive_s=float(cfg["keepalive_s"]),
        log=log,
    )
    sched.start()
    srv = create_server(ctx, host="127.0.0.1", port=int(cfg["port"]))
    srv_th = threading.Thread(target=srv.serve_forever, daemon=True, name="qwen38-http")
    srv_th.start()

    tunnel: TunnelManager | None = None
    shutdown_ev = threading.Event()

    # Keep signal handler strictly reentrant-safe (no print/log I/O inside POSIX signal handler, CAL-003).
    def _on_signal(_signum: int, _frame: Any) -> None:
        shutdown_ev.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    try:
        banner(5, 6, "Tunnel & Self-Test", "loopback validation + cloudflared", t0=t0)
        _loopback_self_test(int(cfg["port"]), str(cfg["api_key"]), str(cfg["served_model_name"]))
        tunnel, endpoint = _start_tunnel_or_fail(cfg, cloudflared_bin, bundle_dir, shutdown_ev)

        banner(6, 6, "Ready", f"keepalive {cfg['keepalive_min']} min from T0", t0=t0)
        log("#" * 70)
        log(f"#  READY — {cfg['served_model_name']} live ({elapsed_str(t0)} since start)")
        log(f"#  ENDPOINT : {endpoint}")
        if not cfg.get("ntfy_topic"):
            log(f"#  API KEY  : {cfg['api_key']}")
        else:
            log("#  API KEY  : <stored locally in ~/.qwen38-tpu-engine.json>")
        log("#" * 70)
        publish_event(
            cfg,
            "ready",
            endpoint=endpoint,
            model=str(cfg["served_model_name"]),
            max_model_len=int(cfg["max_len"]),
            keepalive_min=int(cfg["keepalive_min"]),
            startup_secs=int(time.time() - t0),
        )
        return _keepalive_watch_loop(cfg, sched, ctx, tunnel, endpoint, shutdown_ev, t0)
    finally:
        if tunnel is not None:
            tunnel.stop()
        srv.shutdown()
        srv.server_close()
        srv_th.join(timeout=5.0)
        sched.stop(timeout=30.0)


# ---------------------------------------------------------------------------
# Outer Stdlib Bootstrap Orchestrator
# ---------------------------------------------------------------------------


def _resolve_worker_dir(app_dir: Path) -> tuple[Path, Path]:
    if ENGINE_B64 and not ENGINE_B64.startswith("__"):
        extract_engine_bundle(ENGINE_B64, app_dir)
        log(f"   extracted engine+server bundle to {app_dir}")
        return app_dir, app_dir / "qwen38_kaggle_worker.py"
    if (app_dir / "qwen38_kaggle_worker.py").is_file():
        return app_dir, app_dir / "qwen38_kaggle_worker.py"
    # Standalone git-checkout execution fallback (P2-1).
    script_file = globals().get("__file__")
    if script_file:
        repo_root = Path(script_file).resolve().parent.parent
        if (repo_root / "engine" / "__init__.py").is_file() and (repo_root / "server" / "__init__.py").is_file():
            return repo_root, Path(script_file).resolve()
    raise RuntimeError("ENGINE_B64 is empty and neither /tmp/app nor a local repo checkout was found")


def run_bootstrap(cfg: dict[str, Any], *, base_tmp: Path = Path("/tmp")) -> int:
    """Stdlib-only outer bootstrap: preflight -> extract -> manifest -> venv -> spawn worker."""
    banner(1, 6, "Runtime Bootstrap", f"mode={cfg['mode']}", t0=T0)
    run_preflight(cfg)

    app_dir = base_tmp / "app"
    venv_dir = base_tmp / "venv"
    jax_cache_dir = base_tmp / "jax_cache"
    cloudflared_bin = base_tmp / "cloudflared"

    py_path_root, worker_script = _resolve_worker_dir(app_dir)
    bundle_dir = find_cache_bundle(cfg) if cfg["mode"] == "serve" else None
    manifest = read_manifest(bundle_dir)
    if bundle_dir is not None:
        covers, reasons = manifest_matches(manifest, cfg)
        publish_event(cfg, "cache-restored", covers_this_config=covers, reasons=reasons)
    elif cfg["mode"] == "serve":
        publish_event(cfg, "cache-missing")

    publish_event(cfg, "install")
    py_bin = install_pure_venv(venv_dir, cfg, manifest)
    publish_event(cfg, "installed")

    if cfg.get("tunnel") or cfg["mode"] == "build-cache":
        expected_sha = str(
            cfg.get("cloudflared_sha256") or (manifest.get("cloudflared_sha256") if manifest else "") or ""
        )
        ensure_cloudflared(
            cloudflared_bin,
            bundle_dir,
            download_url=str(cfg.get("cloudflared_url", CLOUDFLARED_URL)),
            expected_sha256=expected_sha,
        )

    prepare_jax_cache(cfg["mode"], bundle_dir, jax_cache_dir)
    runtime_cfg_path = app_dir / "runtime_cfg.json"
    write_runtime_cfg(cfg, runtime_cfg_path)
    child_env = build_worker_env(py_path_root, jax_cache_dir, T0)

    forwarded_sig = [False]
    proc = subprocess.Popen([str(py_bin), str(worker_script), "--worker-config", str(runtime_cfg_path)], env=child_env)

    def _fwd_signal(signum: int, _frame: Any) -> None:
        forwarded_sig[0] = True
        if proc.poll() is None:
            proc.send_signal(signum)

    signal.signal(signal.SIGTERM, _fwd_signal)
    signal.signal(signal.SIGINT, _fwd_signal)
    try:
        rc = proc.wait()
    finally:
        runtime_cfg_path.unlink(missing_ok=True)
    if rc < 0 and not forwarded_sig[0]:
        publish_event(cfg, "failed", step="worker", tail=f"Worker terminated unexpectedly by signal {-rc}")
    return rc


def _run_safely(cfg: dict[str, Any], step: str, fn: Any) -> int:
    try:
        return int(fn(cfg))
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 1
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        log(f"{step} crashed:\n" + _redact_secret(tb[-2000:], str(cfg.get("api_key") or "")))
        publish_event(cfg, "failed", step=step, tail=tb[-2000:])
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Kaggle TPU v5e-8 runtime for qwen38-tpu-engine")
    ap.add_argument("--worker-config", help="Internal: run JAX worker from runtime_cfg.json")
    ap.add_argument("--mode", choices=["serve", "build-cache"])
    ap.add_argument("--precision", choices=list(VALID_PRECISIONS))
    ap.add_argument("--kv-dtype", choices=list(VALID_KV_DTYPES))
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--streams", type=int)
    ap.add_argument("--mtp", type=int, choices=[0, 3])
    ap.add_argument("--weights-dir")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.worker_config:
        cfg_path = Path(args.worker_config)
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_path.unlink(missing_ok=True)
        cfg = resolve_cfg(cfg_data)
        return _run_safely(cfg, "worker", run_worker)

    cli_overrides = {
        k: v
        for k, v in {
            "mode": args.mode,
            "precision": args.precision,
            "kv_dtype": args.kv_dtype,
            "max_len": args.max_len,
            "streams": args.streams,
            "mtp": args.mtp,
            "weights_dir": args.weights_dir,
        }.items()
        if v is not None
    }
    cfg = resolve_cfg(cli_overrides, config_file=Path("serve_config.json"))
    if cfg.get("skip_runtime"):
        return _run_safely(cfg, "worker", run_worker)
    return _run_safely(cfg, "bootstrap", run_bootstrap)


if __name__ == "__main__":
    sys.exit(main())
