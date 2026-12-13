"""Phase 6 deployment tests: `kaggle/launch.py`, `kaggle/serve_kaggle.py`, and E2E `harness_serve.py`."""

from __future__ import annotations

import ast
import base64
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(name: str, path: Path) -> Any:
    """Import scripts from `kaggle/` without creating `kaggle/__init__.py` (avoids PyPI `kaggle` shadowing)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


launch = _load_script_module("_qwen38_launch", REPO_ROOT / "kaggle" / "launch.py")
serve_kaggle = _load_script_module("_qwen38_serve_kaggle", REPO_ROOT / "kaggle" / "serve_kaggle.py")


def test_no_kaggle_init_py_and_stdlib_only_imports() -> None:
    """P0-5: `kaggle/__init__.py` must NOT exist, and both Kaggle scripts must stay strictly stdlib-only at import."""
    assert not (REPO_ROOT / "kaggle" / "__init__.py").exists()
    for script_path in (REPO_ROOT / "kaggle" / "launch.py", REPO_ROOT / "kaggle" / "serve_kaggle.py"):
        tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        forbidden = {"jax", "numpy", "torch", "transformers", "engine", "server", "kaggle"}
        assert not (top_imports & forbidden), f"{script_path.name} has forbidden top-level imports: {top_imports & forbidden}"


def test_launch_packaging_deterministic_size_and_safe_extraction(tmp_path: Path) -> None:
    """Verify deterministic ENGINE_B64, `< 500 KB` script cap, `ast.parse`, and `filter='data'` safe extraction."""
    b64_a = launch.build_engine_b64(REPO_ROOT)
    b64_b = launch.build_engine_b64(REPO_ROOT)
    assert b64_a == b64_b  # deterministic mtime=0 gzip + sorted tar

    cfg = {
        "mode": "serve",
        "weights_dataset": "rahim3/qwen3-8-27b-bf16",
        "precision": "w8a16",
        "kv_dtype": "bf16",
        "max_len": 262144,
        "streams": 3,
        "mtp": 3,
        "api_key": "sk-test-\\1-backslash",
        "ntfy_topic": "q38-0123456789abcdef0123456789abcdef",
    }
    rendered = launch.render_kernel_script(cfg, kernel_src=REPO_ROOT / "kaggle" / "serve_kaggle.py", repo_root=REPO_ROOT)
    assert len(rendered.encode("utf-8")) < launch.MAX_SCRIPT_BYTES
    assert repr("sk-test-\\1-backslash") in rendered
    ast.parse(rendered)

    extracted = serve_kaggle.extract_engine_bundle(b64_a, tmp_path / "app")
    assert (extracted / "engine" / "__init__.py").is_file()
    assert (extracted / "server" / "__init__.py").is_file()
    assert (extracted / "server" / "api.py").is_file()
    assert (extracted / "qwen38_kaggle_worker.py").is_file()

    # Path traversal & symlink tar members must be rejected before extraction.
    bad_buf = io.BytesIO()
    with tarfile.open(fileobj=bad_buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo(name="../escape.py")
        ti.size = 4
        tf.addfile(ti, io.BytesIO(b"evil"))
    with pytest.raises(ValueError, match="Unsafe tar member"):
        serve_kaggle.extract_engine_bundle(base64.b64encode(bad_buf.getvalue()).decode("ascii"), tmp_path / "bad1")

    sym_buf = io.BytesIO()
    with tarfile.open(fileobj=sym_buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo(name="link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError, match="Unsafe tar member"):
        serve_kaggle.extract_engine_bundle(base64.b64encode(sym_buf.getvalue()).decode("ascii"), tmp_path / "bad2")


def test_launch_dry_run_metadata_state_perms_and_secret_hygiene(tmp_path: Path) -> None:
    """Verify --dry-run (serve & build-cache), `is_private='true'`, 0600 state, status parsing & READY banner."""
    out_serve = tmp_path / "dry_serve"
    assert (
        launch.main(
            [
                "serve",
                "--user",
                "tixiano",
                "--precision",
                "w8a16",
                "--kv-dtype",
                "int8",
                "--mtp",
                "3",
                "--cache-dataset",
                "tixiano/qwen38-cache",
                "--dry-run",
                str(out_serve),
            ]
        )
        == 0
    )
    meta = json.loads((out_serve / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "tixiano/qwen38-tpu-serve"
    assert meta["is_private"] == "true" and meta["enable_tpu"] == "true" and meta["enable_gpu"] == "false"
    assert meta["dataset_sources"] == ["rahim3/qwen3-8-27b-bf16", "tixiano/qwen38-cache"]
    assert (out_serve / "serve_kaggle.py").stat().st_size < launch.MAX_SCRIPT_BYTES

    out_cache = tmp_path / "dry_cache"
    assert launch.main(["build-cache", "--user", "tixiano", "--mtp", "0", "--dry-run", str(out_cache)]) == 0
    meta_c = json.loads((out_cache / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta_c["code_file"] == "build_cache_kaggle.py"
    assert meta_c["dataset_sources"] == ["rahim3/qwen3-8-27b-bf16"]
    assert "'api_key': ''" in (out_cache / "build_cache_kaggle.py").read_text(encoding="utf-8")

    # Atomic 0o600 local state file
    st_path = tmp_path / ".qwen38-tpu-engine.json"
    launch.save_state({"kernel": "tixiano/qwen38-tpu-serve", "topic": "q38-abc", "api_key": "sk-local"}, st_path)
    assert stat.S_IMODE(st_path.stat().st_mode) == 0o600
    assert launch.load_state(st_path)["api_key"] == "sk-local"

    # Kaggle CLI v1.6 / v1.7 / v1.8 status parsing
    assert launch.parse_kernel_status('tixiano/qwen38-tpu-serve has status "running"') == "RUNNING"
    assert launch.parse_kernel_status('tixiano/qwen38-tpu-serve has status "KernelWorkerStatus.QUEUED"') == "QUEUED"
    assert launch.parse_kernel_status("tixiano/qwen38-tpu-serve has status KernelWorkerStatus.COMPLETE") == "COMPLETE"

    # READY banner injects local api_key & rejects spoofed endpoint shell injection
    banner_ok = launch.format_ready_banner(
        {"endpoint": "https://fast-fox-123.trycloudflare.com", "model": "qwen3.8-27b", "max_model_len": 262144},
        "sk-local-secret",
    )
    assert "sk-local-secret" in banner_ok and "ANTHROPIC_BASE_URL=https://fast-fox-123.trycloudflare.com" in banner_ok
    banner_bad = launch.format_ready_banner({"endpoint": "https://evil.com; rm -rf /"}, "sk-local-secret")
    assert "<unverified endpoint:" in banner_bad and "ANTHROPIC_BASE_URL=" not in banner_bad

    # Invalid max_len rejected cleanly
    with pytest.raises(SystemExit):
        launch.main(["serve", "--max-len", "1000", "--dry-run", str(tmp_path / "bad")])


def test_serve_kaggle_preflight_manifest_env_cache_and_tunnel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify serve_kaggle TPU pre-flight parsing, manifest pinning, env hygiene, cache bundle & TunnelManager."""
    # 1. TPU check parser
    assert serve_kaggle.parse_tpu_check_output("TPU_CHECK 8 tpu 16896000000 TPU v5 lite")[0] == "ok"
    assert serve_kaggle.parse_tpu_check_output("TPU_CHECK 8 tpu 8000000000 TPU small")[0] == "fail"
    assert serve_kaggle.parse_tpu_check_output("TPU_CHECK 1 cpu -1 cpu")[0] == "fail"
    assert serve_kaggle.parse_tpu_check_output("TPU_CHECK 0 none -1 No jellyfish device found")[0] == "fail"
    assert serve_kaggle.parse_tpu_check_output("TPU_CHECK 0 none -1 ImportError: foo")[0] == "inconclusive"

    # 2. Dataset mount & nested discovery
    inp = tmp_path / "kaggle_input"
    w_nested = inp / "datasets" / "rahim3" / "qwen3-8-27b-bf16" / "weights"
    w_nested.mkdir(parents=True)
    (w_nested / "config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}), encoding="utf-8")
    (w_nested / "model-00001.safetensors").write_bytes(b"0")
    cfg = serve_kaggle.resolve_cfg({"mode": "serve", "weights_dataset": "rahim3/qwen3-8-27b-bf16"})
    found_w = serve_kaggle.find_weights_dir(cfg, input_roots=(inp / "datasets", inp))
    assert found_w == w_nested

    # Polymorphic eos_token_id parsing
    class _MiniTok:
        def token_to_id(self, s: str) -> int | None:
            return {"<|im_end|>": 151645, "<|endoftext|>": 151643}.get(s)

    assert serve_kaggle.parse_eos_token_ids(w_nested, _MiniTok()) == [151643, 151645]
    (w_nested / "generation_config.json").write_text(json.dumps({"eos_token_id": 99}), encoding="utf-8")
    assert serve_kaggle.parse_eos_token_ids(w_nested, _MiniTok()) == [99, 151643, 151645]

    # 3. Manifest matching & uv pinning (libtpu + --exclude-newer)
    manifest = {
        "built": "2026-12-13",
        "packages": {"jax": "0.10.2", "libtpu": "0.0.42.1"},
        "precision": "w8a16",
        "kv_dtype": "bf16",
        "max_len": 262144,
        "mtp": 3,
        "gdn_backend": "xla",
        "gdn_chunk_prec": "highest",
        "gdn_rec_prec": "f32",
        "prefill_buckets": [64, 128, 256, 512, 1024],
        "compiled_batch_sizes": [1, 2, 3],
    }
    ok, reasons = serve_kaggle.manifest_matches(manifest, cfg)
    assert ok and not reasons
    uv_args = serve_kaggle.build_uv_install_args("/tmp/venv/bin/python", cfg, manifest)
    assert "libtpu==0.0.42.1" in uv_args and "--exclude-newer" in uv_args and "jinja2>=3.1.6,<4" in uv_args
    assert not any("torch" in a or "transformers" in a for a in uv_args)

    cfg_diff = serve_kaggle.resolve_cfg({"precision": "bf16"})
    ok2, reasons2 = serve_kaggle.manifest_matches(manifest, cfg_diff)
    assert not ok2 and any("precision" in r for r in reasons2)

    # 4. Worker env strips TPU_LIBRARY_PATH and preserves QWEN38_T0 + JAX cache knobs
    w_env = serve_kaggle.build_worker_env(
        tmp_path / "app",
        tmp_path / "jax_cache",
        12345.5,
        base_env={"TPU_LIBRARY_PATH": "/stale/libtpu.so", "PATH": "/usr/bin"},
    )
    assert "TPU_LIBRARY_PATH" not in w_env
    assert w_env["JAX_COMPILATION_CACHE_DIR"] == str(tmp_path / "jax_cache")
    assert w_env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] == "0"
    assert w_env["QWEN38_T0"] == "12345.500"

    # 5. runtime_cfg.json written atomically with 0o600 & publish_event NEVER leaks api_key
    rcfg_path = tmp_path / "runtime_cfg.json"
    serve_kaggle.write_runtime_cfg(cfg, rcfg_path)
    assert stat.S_IMODE(rcfg_path.stat().st_mode) == 0o600

    captured_ntfy: list[dict[str, Any]] = []

    class _FakeResp:
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 10) -> _FakeResp:
        captured_ntfy.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    monkeypatch.setattr(serve_kaggle.urllib.request, "urlopen", _fake_urlopen)
    serve_kaggle.publish_event(
        {"ntfy_topic": "q38-test"},
        "ready",
        endpoint="https://ok-1.trycloudflare.com",
        api_key="sk-MUST-NOT-LEAK",
        tail="x" * 4000,
    )
    assert len(captured_ntfy) == 1
    msg_obj = json.loads(captured_ntfy[0]["message"])
    assert "api_key" not in msg_obj and "sk-MUST-NOT-LEAK" not in captured_ntfy[0]["message"]
    assert len(msg_obj["tail"]) == serve_kaggle._MAX_NTFY_TAIL_CHARS

    # 6. copy_cache_bundle strips api_key and enforces max_bytes cap
    exp_d = tmp_path / "exported"
    jc_d = tmp_path / "jax_cache"
    exp_d.mkdir()
    jc_d.mkdir()
    (exp_d / "prog.jaxexp").write_bytes(b"1234")
    (jc_d / "entry").write_bytes(b"5678")
    out_bundle = tmp_path / "working" / "cache_bundle"
    total = serve_kaggle.copy_cache_bundle(exp_d, jc_d, None, {**manifest, "api_key": "secret"}, out_bundle)
    assert total == 8 and "api_key" not in (out_bundle / "manifest.json").read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="exceeds budget"):
        serve_kaggle.copy_cache_bundle(exp_d, jc_d, None, manifest, tmp_path / "working" / "too_big", max_bytes=4)

    # 7. prepare_jax_cache copies writable in serve mode and starts clean in build-cache mode
    dest_jc = tmp_path / "tmp_jc"
    assert serve_kaggle.prepare_jax_cache("serve", out_bundle, dest_jc) is True
    assert (dest_jc / "entry").read_bytes() == b"5678"
    assert serve_kaggle.prepare_jax_cache("build-cache", out_bundle, dest_jc) is False
    assert not (dest_jc / "entry").exists()

    # 8. TunnelManager retries with --protocol http2 on attempt 2 and drains stdout without deadlock
    fake_cf = tmp_path / "fake_cf.sh"
    fake_cf.write_text(
        "#!/bin/sh\n"
        'for a in "$@"; do\n'
        '  if [ "$a" = "http2" ]; then\n'
        '    echo "INF | https://retry-http2-ok.trycloudflare.com"\n'
        "    sleep 5\n"
        "    exit 0\n"
        "  fi\n"
        "done\n"
        'echo "ERR quic blocked"\n'
        "exit 1\n",
        encoding="utf-8",
    )
    fake_cf.chmod(0o755)
    tm = serve_kaggle.TunnelManager(fake_cf, 8000, log_fn=lambda *_: None)
    try:
        url = tm.start(attempts=2, wait_s=5.0)
        assert url == "https://retry-http2-ok.trycloudflare.com"
        assert tm.is_alive()
    finally:
        tm.stop()
    assert not tm.is_alive()


def test_harness_serve_e2e_tp8() -> None:
    """Run full E2E CPU TP=8 harness (`tests/harness_serve.py`) under 60 s."""
    import jax

    if len(jax.devices()) != 8:
        pytest.skip("Requires XLA_FLAGS=--xla_force_host_platform_device_count=8")
    harness = _load_script_module("_qwen38_harness_serve", REPO_ROOT / "tests" / "harness_serve.py")
    res = harness.run_harness(verbose=False)
    assert res["elapsed_s"] < 60.0, f"Harness exceeded 60s budget: {res}"
    assert res["mtp_steps"] > 0
    assert res["prefix_hits"] >= 1 and res["snap_pins"] >= 1 and res["snap_parks"] >= 1 and res["snap_hits"] >= 1
    assert res["aot_exported"] > 0 and res["rejected"] >= 1
