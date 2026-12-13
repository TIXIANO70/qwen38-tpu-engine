"""Phase 4 tests: AOT disk cache (.jaxexp), HBM accounting, SnapStore (4 unique kv shards), MtpPolicy, Scheduler."""

from __future__ import annotations

import enum
import importlib.metadata
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

from engine import aot
from engine.aot import AOTDiskCache, engine_context
from engine.config import Cfg
from engine.engine import DeviceSampler, Qwen38Engine, delete_cache, make_mesh
from engine.scheduler import (
    MtpPolicy,
    QueueFullError,
    QueueTimeoutError,
    Request,
    Scheduler,
    SnapStore,
    _Stream,
    estimate_kv_set_gb,
    find_system_end,
    free_gb_chip0,
    make_system_end_fn,
    match_prefix,
    strip_prompt_noise,
)
from engine.weights import init_random_params


def _require_8_devices() -> None:
    if len(jax.devices()) < 8:
        pytest.skip("Requires 8 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)")


def _mini_tp8_cfg(**overrides: Any) -> Cfg:
    base: dict[str, Any] = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "vocab_size": 256,
        "tie_word_embeddings": False,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "max_position_embeddings": 128,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "partial_rotary_factor": 0.25,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "num_nextn_predict_layers": 1,
        "max_len": 128,
        "kv_block": 32,
        "snap_chunk": 32,
        "quant_min_size": 0,
    }
    base.update(overrides)
    return Cfg(**base)


def _run_engine_sequence(eng: Qwen38Engine) -> dict[str, Any]:
    """Exercise every AOT program family on `eng` and return host arrays for bit-exact comparison."""
    out: dict[str, Any] = {}
    c1 = eng.alloc_cache()
    c2 = eng.alloc_cache()
    try:
        p1 = np.array([3, 11, 27, 45, 88, 129, 200, 250, 7, 19], dtype=np.int32)
        b16 = np.zeros((16,), dtype=np.int32)
        b16[: len(p1)] = p1
        z1 = eng.prefill_piece(c1, b16, pos=0, valid_len=len(p1))
        out["prefill_z1"] = np.asarray(z1)

        s_g = DeviceSampler(0.0, 1.0, 0, seed=0)
        t1 = eng.sample_first_token(z1, s_g)
        out["first_t1"] = t1

        p2 = np.arange(5, 25, dtype=np.int32)
        b32 = np.zeros((32,), dtype=np.int32)
        b32[: len(p2)] = p2
        z2 = eng.prefill_piece(c2, b32, pos=0, valid_len=len(p2))
        t2 = eng.sample_first_token(z2, s_g)
        out["first_t2"] = t2

        # Batched plain decode (B=1 and B=2)
        dec1 = eng.decode_rows([c1], [t1], [len(p1)], s_g)
        out["dec_b1"] = dec1.copy()
        t1 = int(dec1[0])
        pos1 = len(p1) + 1
        pos2 = len(p2)

        s_vec = DeviceSampler([0.0, 0.0], [1.0, 1.0], [0, 0], seed=0)
        dec2 = eng.decode_rows([c1, c2], [t1, t2], [pos1, pos2], s_vec)
        out["dec_b2"] = dec2.copy()
        t1, t2 = int(dec2[0]), int(dec2[1])
        pos1 += 1
        pos2 += 1

        # MTP B=2 with two different stop_ids tuples (single-signature AOT contract!)
        dr, ca, q_p = eng.mtp_start_rows([c1, c2], [t1, t2], [pos1, pos2], s_vec)
        a1, b_1, dr, ca, q_p = eng.mtp_step_rows(
            [c1, c2], [t1, t2], dr, ca, q_p, [pos1, pos2], s_vec, stop_ids=(1,)
        )
        pos1 += int(a1[0]) + 1
        pos2 += int(a1[1]) + 1
        t1, t2 = int(b_1[0]), int(b_1[1])
        a2, b_2, dr, ca, q_p = eng.mtp_step_rows(
            [c1, c2], [t1, t2], dr, ca, q_p, [pos1, pos2], s_vec, stop_ids=(2, 3)
        )
        delete_cache((dr, ca, q_p))
        out["mtp_a"] = np.stack([a1, a2])
        out["mtp_bonus"] = np.stack([b_1, b_2])

        # SnapStore chunk programs
        sl = eng.snapshot_chunk(c1, 0)
        eng.restore_chunk(c2, sl, 0)
        out["snap_kv0"] = np.asarray(sl[0]["kv"] if "kv" in sl[0] else sl[0]["k"])
        delete_cache(sl)
        return out
    finally:
        delete_cache(c1)
        delete_cache(c2)


# ---------------------------------------------------------------------------
# 1. AOT Disk Cache (.jaxexp) tests
# ---------------------------------------------------------------------------


def test_aot_roundtrip_export_then_load_tp8(tmp_path: Path) -> None:
    """Export all Qwen38Engine programs to .jaxexp, reload on a fresh engine with 0 traces, verify bit-exactness."""
    _require_8_devices()
    pytest.importorskip("flatbuffers")
    mesh = make_mesh(shape=(4, 2))
    cfg = _mini_tp8_cfg(weight_dtype="w8a16", kv_dtype="int8", gdn_backend="pallas")
    params, specs = init_random_params(cfg, seed=71, mesh=mesh, has_mtp=True)

    # 1. Plain jax.jit reference
    eng_ref = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)
    ref = _run_engine_sequence(eng_ref)

    # 2. Cold AOTDiskCache -> traces, exports, writes atomically, re-deserializes
    exp_dir = tmp_path / "exported"
    logs: list[str] = []
    cache_holder: dict[str, Any] = {}
    cache_cold = AOTDiskCache(
        write_dir=exp_dir,
        context=lambda: engine_context(cache_holder["eng"]),
        log=logs.append,
        strict_single_signature=True,
    )
    eng_cold = Qwen38Engine(
        cfg, params, specs, mesh, jit_wrapper=cache_cold.jit, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128
    )
    cache_holder["eng"] = eng_cold
    first = _run_engine_sequence(eng_cold)

    assert cache_cold.stats["failed"] == 0, (cache_cold.stats, logs)
    assert cache_cold.stats["traced"] == 0, (cache_cold.stats, logs)
    assert cache_cold.stats["loaded"] == 0, (cache_cold.stats, logs)
    exported_files = list(exp_dir.glob(f"*{aot.EXT}"))
    tmp_leftovers = list(exp_dir.glob("*.tmp"))
    assert len(tmp_leftovers) == 0
    assert len(exported_files) == cache_cold.stats["exported"] >= 14

    # 3. Warm read-only AOTDiskCache on a brand-new engine -> 100% loaded, 0 exported/traced/failed
    cache_warm = AOTDiskCache(
        write_dir=None,
        read_dirs=[exp_dir],
        context=lambda: engine_context(cache_holder["eng"]),
        log=logs.append,
        strict_single_signature=True,
    )
    eng_warm = Qwen38Engine(
        cfg, params, specs, mesh, jit_wrapper=cache_warm.jit, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128
    )
    cache_holder["eng"] = eng_warm
    second = _run_engine_sequence(eng_warm)

    assert cache_warm.stats["loaded"] == len(exported_files), (cache_warm.stats, logs)
    assert cache_warm.stats["exported"] == 0
    assert cache_warm.stats["traced"] == 0
    assert cache_warm.stats["failed"] == 0
    assert "loaded" in cache_warm.summary()

    for key in ("first_t1", "first_t2"):
        assert first[key] == second[key] == ref[key]
    for key in ("dec_b1", "dec_b2", "mtp_a", "mtp_bonus", "snap_kv0"):
        np.testing.assert_array_equal(first[key], second[key])
        np.testing.assert_array_equal(first[key], ref[key])
    np.testing.assert_array_equal(first["prefill_z1"], second["prefill_z1"])
    np.testing.assert_allclose(first["prefill_z1"], ref["prefill_z1"], rtol=1e-5, atol=1e-5)

    # 4. Changing config context invalidates old `.jaxexp` files (module-level configure/jit facade)
    cfg_alt = cfg.with_overrides(gdn_rec_prec="bf16")
    try:
        aot.configure(
            write_dir=exp_dir,
            context=lambda: engine_context(eng_alt),
            log=logs.append,
        )
        eng_alt = Qwen38Engine(
            cfg_alt, params, specs, mesh, jit_wrapper=aot.jit, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128
        )
        c_alt = eng_alt.alloc_cache()
        try:
            _ = eng_alt.prefill_piece(c_alt, np.zeros((16,), dtype=np.int32), pos=0, valid_len=4)
        finally:
            delete_cache(c_alt)
        assert aot.STORE.stats["loaded"] == 0
        assert aot.STORE.stats["exported"] >= 4
    finally:
        aot.reset()


def test_aot_hashing_enum_lazy_imports_and_libtpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _stable/_flags handle Enum, lazy module imports stay invariant, and missing libtpu -> 'none'."""

    class Color(enum.Enum):
        RED = "red"
        BLUE = "blue"

    class Mode(enum.IntEnum):
        FAST = 1

    # Enum identity distinct from raw string/int; bool distinct from int
    assert aot._stable(Color.RED) != aot._stable("red")
    assert aot._stable(Color.RED) != aot._stable(Color.BLUE)
    assert aot._stable(Mode.FAST) != aot._stable(1)
    assert aot._stable(True) != aot._stable(1)
    assert aot._stable({"b": 2, "a": 1}) == aot._stable({"a": 1, "b": 2})
    assert aot._stable(jnp.bfloat16) == "dtype:bfloat16"
    assert aot._stable(P("kv", None)) == "P('kv', None)"

    # Missing libtpu package must safely return "none"
    def _missing_libtpu(pkg: str) -> str:
        if pkg == "libtpu":
            raise importlib.metadata.PackageNotFoundError("libtpu")
        return importlib.metadata.version(pkg)

    monkeypatch.setattr(importlib.metadata, "version", _missing_libtpu)
    assert aot._libtpu_version() == "none"

    # Lazy import invariance: popping engine.pallas_gdn before configure still imports it & yields identical _flags()
    saved_mod = sys.modules.pop("engine.pallas_gdn", None)
    try:
        cache = AOTDiskCache(write_dir=tmp_path / "exp", log=lambda *_: None)
        assert "engine.pallas_gdn" in sys.modules
        flags_before = aot._stable(aot._flags())
        import engine.pallas_gdn as pg  # noqa: F401

        assert aot._stable(aot._flags()) == flags_before
        assert "|none|" in cache.tag

        # Temporarily attach an Enum uppercase flag on engine.pallas_gdn and verify _flags() picks it up
        monkeypatch.setattr(pg, "TEST_ENUM_FLAG", Color.RED, raising=False)
        flags_red = aot._stable(aot._flags())
        monkeypatch.setattr(pg, "TEST_ENUM_FLAG", Color.BLUE, raising=False)
        flags_blue = aot._stable(aot._flags())
        assert flags_red != flags_blue
    finally:
        if saved_mod is not None and "engine.pallas_gdn" not in sys.modules:
            sys.modules["engine.pallas_gdn"] = saved_mod

    # engine_context must capture dict(eng.mesh.shape)
    _require_8_devices()
    mesh8 = make_mesh(shape=(4, 2))
    mesh1 = make_mesh(devices=jax.devices()[:1], shape=(1, 1))
    cfg = _mini_tp8_cfg()
    p8, s8 = init_random_params(cfg, seed=3, mesh=mesh8, has_mtp=False)
    p1, s1 = init_random_params(cfg, seed=3, mesh=mesh1, has_mtp=False)
    e8 = Qwen38Engine(cfg, p8, s8, mesh8)
    e1 = Qwen38Engine(cfg, p1, s1, mesh1)
    ctx8 = engine_context(e8)
    ctx1 = engine_context(e1)
    assert "'kv':4" in ctx8 and "'rep':2" in ctx8
    assert ctx8 != ctx1


def test_aot_fallbacks_second_signature_and_is_deleted_guard(tmp_path: Path) -> None:
    """Verify inactive plain jit, second-signature fallback/strict mode, and Spec §5.2 is_deleted() guard."""
    pytest.importorskip("flatbuffers")

    # 1. Inactive cache returns plain jax.jit
    inactive = AOTDiskCache()
    assert not inactive.active
    plain = inactive.jit(lambda x: x + 1, "inc")
    assert not isinstance(plain, aot._Program)
    assert int(plain(jnp.int32(4))) == 5

    # 2. Second signature fallback (non-strict) vs RuntimeError (strict)
    cache = AOTDiskCache(write_dir=tmp_path / "sig", log=lambda *_: None, strict_single_signature=False)
    f = cache.jit(lambda x: x * 2, "double")
    np.testing.assert_array_equal(np.asarray(f(jnp.arange(4, dtype=jnp.int32))), [0, 2, 4, 6])
    assert f.origin == "exported"
    np.testing.assert_array_equal(np.asarray(f(jnp.arange(3, dtype=jnp.int32))), [0, 2, 4])
    assert f.origin == "traced"

    strict_cache = AOTDiskCache(write_dir=tmp_path / "sig", log=lambda *_: None, strict_single_signature=True)
    g = strict_cache.jit(lambda x: x * 2, "double")
    np.testing.assert_array_equal(np.asarray(g(jnp.arange(4, dtype=jnp.int32))), [0, 2, 4, 6])
    assert g.origin == "loaded"
    with pytest.raises(RuntimeError, match="second signature"):
        _ = g(jnp.arange(3, dtype=jnp.int32))

    # 3. _first() fallback when donated input is NOT deleted -> recovers via plain jax.jit
    c_ok = AOTDiskCache(write_dir=tmp_path / "fb_ok", log=lambda *_: None)
    p_ok = c_ok.jit(lambda x: x + 10, "fb_ok", donate_argnums=(0,))
    assert isinstance(p_ok, aot._Program)

    def _fail_without_delete(_args):
        p_ok.origin = "loaded"

        def _bad(_x):
            raise RuntimeError("compile mismatch before execution")

        return _bad

    p_ok._resolve = _fail_without_delete  # type: ignore[method-assign]
    x_live = jnp.array([1, 2, 3], dtype=jnp.int32)
    res = p_ok(x_live)
    assert p_ok.origin == "traced"
    assert c_ok.stats["failed"] == 1
    np.testing.assert_array_equal(np.asarray(res), [11, 12, 13])

    # 4. _first() guard when donated input WAS deleted -> MUST NOT retry jax.jit, re-raises original error
    c_del = AOTDiskCache(write_dir=tmp_path / "fb_del", log=lambda *_: None)
    p_del = c_del.jit(lambda x: x + 10, "fb_del", donate_argnums=(0,))
    assert isinstance(p_del, aot._Program)

    def _fail_after_delete(_args):
        p_del.origin = "loaded"

        def _bad_consumes(x):
            x.delete()
            raise ValueError("mid-execution failure after donation")

        return _bad_consumes

    p_del._resolve = _fail_after_delete  # type: ignore[method-assign]
    x_doomed = jnp.array([7, 8], dtype=jnp.int32)
    with pytest.raises(ValueError, match="mid-execution failure after donation"):
        _ = p_del(x_doomed)
    assert x_doomed.is_deleted()
    assert p_del.origin == "loaded"  # Never fell back to plain jax.jit!
    assert c_del.stats["traced"] == 0
    assert c_del.stats["failed"] == 1


# ---------------------------------------------------------------------------
# 2. HBM Accounting (free_gb_chip0 & estimate_kv_set_gb)
# ---------------------------------------------------------------------------


def test_free_gb_chip0_cpu_and_2d_shard_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify free_gb_chip0 returns inf on CPU and sums exact per-shard chip-0 bytes on 2D ('kv','rep') mesh."""
    _require_8_devices()
    mesh = make_mesh(shape=(4, 2))
    d0 = mesh.devices.flat[0]

    # CPU backend exposes no bytes_limit -> float('inf')
    assert math.isinf(free_gb_chip0(d0))

    # Build 3 live sharded arrays + 1 deleted array on mesh(4, 2)
    kv_arr = jax.device_put(np.zeros((4, 64, 16), dtype=np.float32), NamedSharding(mesh, P("kv", None, None)))
    tp_arr = jax.device_put(np.zeros((64, 32), dtype=np.float32), NamedSharding(mesh, P(("kv", "rep"), None)))
    rep_arr = jax.device_put(np.zeros((16,), dtype=np.float32), NamedSharding(mesh, P()))
    del_arr = jax.device_put(np.zeros((128,), dtype=np.float32), NamedSharding(mesh, P()))
    del_arr.delete()

    try:
        # Exact expected bytes on chip 0:
        # kv_arr: 1/4 of global (replicated 2x across 'rep', NOT 1/8!)
        # tp_arr: 1/8 of global
        # rep_arr: 1/1 of global
        # del_arr: 0 (deleted)
        expected_d0_bytes = (4 * 64 * 16 * 4) // 4 + (64 * 32 * 4) // 8 + (16 * 4)
        bytes_limit = 16_000_000_000

        class _FakeD0:
            def memory_stats(self) -> dict[str, int]:
                return {"bytes_limit": bytes_limit, "bytes_in_use": expected_d0_bytes}

            def __eq__(self, other: object) -> bool:
                return other == d0

        monkeypatch.setattr(jax, "live_arrays", lambda: [kv_arr, tp_arr, rep_arr, del_arr])
        got_gb = free_gb_chip0(_FakeD0())
        assert got_gb == pytest.approx((bytes_limit - expected_d0_bytes) / 1e9, rel=1e-9)
    finally:
        delete_cache((kv_arr, tp_arr, rep_arr))

    # Verify estimate_kv_set_gb matches Spec §3.3 HBM budget for 27B production config
    prod_bf16 = estimate_kv_set_gb(Cfg(kv_dtype="bf16"), mesh, has_mtp=True)
    prod_int8 = estimate_kv_set_gb(Cfg(kv_dtype="int8"), mesh, has_mtp=True)
    assert 4.55 < prod_bf16 < 4.62
    assert 2.30 < prod_int8 < 2.37


# ---------------------------------------------------------------------------
# 3. SnapStore (multi-chunk + 4 unique "kv" shards + LRU + pinning + parity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_dtype", ["bf16", "int8"])
def test_snapstore_multichunk_4_unique_kv_shards_lru_and_parity(kv_dtype: str) -> None:
    """Verify SnapStore multi-chunk park/restore stores ONLY 4 unique kv shards and keeps bit-exact parity."""
    _require_8_devices()
    mesh = make_mesh(shape=(4, 2))
    cfg = _mini_tp8_cfg(weight_dtype="bf16", kv_dtype=kv_dtype, snap_chunk=32, max_len=128)
    params, specs = init_random_params(cfg, seed=83, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    # Prompt of length 45 > snap_chunk=32 -> requires ceil(45/32) = 2 chunks!
    rng = np.random.default_rng(17)
    prompt_45 = rng.integers(1, cfg.vocab_size, size=(45,), dtype=np.int32)
    suffix_5 = rng.integers(1, cfg.vocab_size, size=(5,), dtype=np.int32)

    c_src = eng.alloc_cache()
    c_rst = None
    try:
        # Prefill 45 tokens in 2 pieces (32 + 13)
        _ = eng.prefill_piece(c_src, prompt_45[:32], pos=0, valid_len=32)
        b32 = np.zeros((32,), dtype=np.int32)
        b32[:13] = prompt_45[32:]
        _ = eng.prefill_piece(c_src, b32, pos=32, valid_len=13)

        state: dict[str, Any] = {}
        store = SnapStore(eng, max_bytes=100_000_000, log=lambda *_: None, state=state)
        entry = store.park(prompt_45.tolist(), c_src, pos=45, pinned=False)
        assert entry is not None
        assert len(entry.kv_chunks) == 2

        # Source cache MUST remain completely live after non-donating park()
        for leaf in jax.tree_util.tree_leaves(c_src):
            if isinstance(leaf, jax.Array):
                assert not leaf.is_deleted()

        # Verify host KV storage equals STRICTLY 4 unique "kv" shards (NOT 8 chips!)
        n_kv_layers = cfg.num_superblocks + 1  # backbone + MTP
        n_kv = int(mesh.shape["kv"])
        assert n_kv == 4
        if kv_dtype == "int8":
            # Per layer per chunk across 4 unique kv shards: kv int32[4, 32, d_h//2] + ks/vs fp32[4*32]
            expected_kv_per_layer_chunk = (
                n_kv * cfg.snap_chunk * (cfg.head_dim // 2) * 4 + 2 * (n_kv * cfg.snap_chunk * 4)
            )
        else:
            expected_kv_per_layer_chunk = 2 * (n_kv * cfg.snap_chunk * cfg.head_dim * 2)
        expected_kv_bytes = 2 * n_kv_layers * expected_kv_per_layer_chunk
        assert entry.kv_bytes == expected_kv_bytes

        # All 8 unique shards stored for GDN layers
        expected_gdn_bytes = cfg.num_gdn_layers * (
            (cfg.linear_conv_kernel_dim - 1) * cfg.gdn_qkv_dim * 2
            + cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * 4
        )
        assert entry.gdn_bytes == expected_gdn_bytes

        # match_prefix strictly requires len(prompt) > n (never matches exact same length!)
        assert store.lookup(prompt_45.tolist()) == (0, None)
        full_prompt = prompt_45.tolist() + suffix_5.tolist()
        k_hit, hit_entry = store.lookup(full_prompt)
        assert k_hit == 45 and hit_entry is entry

        # Restore and verify bit-exact continuation (prefill suffix + plain decode + MTP!)
        c_rst = store.restore(entry)
        suf_buf = np.zeros((16,), dtype=np.int32)
        suf_buf[: len(suffix_5)] = suffix_5
        z_src = eng.prefill_piece(c_src, suf_buf, pos=45, valid_len=len(suffix_5))
        z_rst = eng.prefill_piece(c_rst, suf_buf, pos=45, valid_len=len(suffix_5))
        np.testing.assert_array_equal(np.asarray(z_src), np.asarray(z_rst))

        t_src = eng.sample_first_token(z_src, DeviceSampler(0.0, 1.0, 0, seed=0))
        t_rst = eng.sample_first_token(z_rst, DeviceSampler(0.0, 1.0, 0, seed=0))
        assert t_src == t_rst

        # Continue 1 plain step + 2 MTP steps -> bit-exact
        pos = 50
        t_src = int(eng.decode_rows([c_src], [t_src], [pos], DeviceSampler(0.0, 1.0, 0, seed=0))[0])
        t_rst = int(eng.decode_rows([c_rst], [t_rst], [pos], DeviceSampler(0.0, 1.0, 0, seed=0))[0])
        assert t_src == t_rst
        pos += 1

        s1 = DeviceSampler(0.0, 1.0, 0, seed=0)
        s2 = DeviceSampler(0.0, 1.0, 0, seed=0)
        dr1, ca1, q1 = eng.mtp_start(c_src, t_src, pos, s1)
        dr2, ca2, q2 = eng.mtp_start(c_rst, t_rst, pos, s2)
        a1, b1, dr1, ca1, q1 = eng.mtp_step(c_src, t_src, dr1, ca1, q1, pos, s1)
        a2, b2, dr2, ca2, q2 = eng.mtp_step(c_rst, t_rst, dr2, ca2, q2, pos, s2)
        delete_cache((dr1, ca1, q1, dr2, ca2, q2))
        assert (a1, b1) == (a2, b2)

        # LRU eviction preserves pinned entries and supersedes older prefixes (keeps 2 latest unpinned turns)
        one_sz = entry.nbytes
        lru_store = SnapStore(eng, max_bytes=int(one_sz * 2.5), log=lambda *_: None)
        e_pin = lru_store.park(prompt_45[:10].tolist(), c_src, pos=10, pinned=True)
        e_t1 = lru_store.park(prompt_45[:12].tolist(), c_src, pos=12, pinned=False)
        e_t2 = lru_store.park(prompt_45[:20].tolist(), c_src, pos=20, pinned=False)
        e_t3 = lru_store.park(prompt_45[:30].tolist(), c_src, pos=30, pinned=False)
        assert e_pin is not None and e_t1 is not None and e_t2 is not None and e_t3 is not None
        # e_t1 (oldest prefix of e_t3) superseded while e_t2 (previous turn) and e_t3 remain; e_pin kept
        assert e_pin.ids in lru_store.entries
        assert e_t1.ids not in lru_store.entries
        assert e_t2.ids in lru_store.entries and e_t3.ids in lru_store.entries

        # Tighter budget evicts unpinned before pinned
        tight = SnapStore(eng, max_bytes=int(e_pin.nbytes * 2.1), log=lambda *_: None)
        p_a = tight.park(prompt_45[:8].tolist(), c_src, pos=8, pinned=True)
        u_b = tight.park([99] * 8, c_src, pos=8, pinned=False)
        u_c = tight.park([77] * 8, c_src, pos=8, pinned=False)
        assert p_a is not None and u_b is not None and u_c is not None
        assert p_a.ids in tight.entries
        assert u_b.ids not in tight.entries
        assert u_c.ids in tight.entries
    finally:
        delete_cache(c_src)
        if c_rst is not None:
            delete_cache(c_rst)


# ---------------------------------------------------------------------------
# 4. STRIP_PATTERNS, system_end, match_prefix
# ---------------------------------------------------------------------------


def test_strip_patterns_system_end_and_match_prefix() -> None:
    """Verify Claude Code noise stripping, strict system_end pinning rules, and match_prefix len > n."""
    dirty = (
        "x-anthropic-billing-header: cc_version=1.2.3; session=abc\n"
        "You are a helpful coding assistant.\n"
        "  <total_tokens>14280 / 200000</total_tokens>  \n"
        "Follow instructions carefully."
    )
    cleaned = strip_prompt_noise(dirty)
    assert "x-anthropic-billing-header" not in cleaned
    assert "<total_tokens>" not in cleaned
    assert "You are a helpful coding assistant." in cleaned
    assert "Follow instructions carefully." in cleaned

    # Synthetic tokenizer for make_system_end_fn
    vocab = {"<|im_start|>system\n": [101, 102], "<|im_end|>\n": [103, 104]}
    sys_end = make_system_end_fn(lambda s: vocab[s], base_min=10)

    # Valid leading system prompt (end = 12 >= base_min=10 and < len=16)
    prompt_ok = [101, 102] + [5] * 8 + [103, 104] + [7, 8, 9, 10]
    assert sys_end(prompt_ok) == 12

    # Must cut at the FIRST <|im_end|>\n even if later turns contain another
    prompt_multi = prompt_ok + [103, 104, 11]
    assert sys_end(prompt_multi) == 12

    # Must NOT pin if prompt does not start with <|im_start|>system\n
    prompt_user_first = [200, 102] + [5] * 8 + [103, 104] + [7, 8]
    assert sys_end(prompt_user_first) == 0

    # Must NOT pin if system section shorter than base_min
    prompt_short_sys = [101, 102, 5, 6, 103, 104, 7, 8, 9, 10, 11]
    assert sys_end(prompt_short_sys) == 0

    # Must NOT pin if system section consumes entire prompt (end == len(prompt))
    prompt_only_sys = [101, 102] + [5] * 8 + [103, 104]
    assert sys_end(prompt_only_sys) == 0

    # find_system_end direct call
    assert find_system_end(prompt_ok, system_prefix_ids=[101, 102], im_end_nl_ids=[103, 104], base_min=10) == 12

    # match_prefix enforces strict 0 < pos < len(prompt)
    assert match_prefix([1, 2, 3], 3, [1, 2, 3]) == 0
    assert match_prefix([1, 2, 3], 3, [1, 2, 3, 4]) == 3
    assert match_prefix([1, 2, 9], 3, [1, 2, 3, 4]) == 0
    assert match_prefix([], 0, [1, 2]) == 0


# ---------------------------------------------------------------------------
# 5. MtpPolicy calibration, hysteresis & 4 _spec_ok guards
# ---------------------------------------------------------------------------


def test_mtp_policy_calibration_hysteresis_and_spec_ok_guards() -> None:
    """Verify MtpPolicy calibration (discarding step 0), B=1/B=2 decisions, and all 4 _spec_ok guards."""
    _require_8_devices()
    mesh = make_mesh(shape=(4, 2))
    cfg = _mini_tp8_cfg(weight_dtype="bf16", kv_dtype="bf16")
    params, specs = init_random_params(cfg, seed=91, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    pol = MtpPolicy(prior=2.8, alpha=0.5, hold=2, stay=0.9, probe=3)
    costs = pol.calibrate(eng, batch_sizes=(1, 2), warmup_discard=1, measure_steps=2)
    assert 1 in costs and 2 in costs
    assert costs[1][0] > 0.0 and costs[1][1] > 0.0
    assert costs[2][0] > 0.0 and costs[2][1] > 0.0

    # Deterministic policy check for B=1 and B=2: mtp=20ms, plain=10ms -> break-even at 2.0 tok/step
    det_pol = MtpPolicy(costs={1: (20.0, 10.0), 2: (20.0, 10.0)}, prior=2.5, alpha=0.5, hold=2, stay=0.9, probe=3)
    sched = Scheduler(eng, stop_ids=(0,), max_streams=2, spec=det_pol, prefill_buckets=(16, 32), snap_host_gb=0.0)

    def _dummy_stream(
        *,
        out_len: int = 1,
        max_new: int = 20,
        pos: int = 10,
        budget: tuple[int, int, Sequence[int]] | None = None,
        force: list[int] | None = None,
    ) -> _Stream:
        req = Request([1, 2, 3], max_new=max_new, budget=budget)
        req.out = [5] * out_len
        s = _Stream(req, {}, pos=pos, fed=[1, 2, 3], tok=5, max_new=max_new)
        if force is not None:
            s.force = list(force)
        return s

    # All 4 _spec_ok guards (Spec §5.1.2)
    s_good = _dummy_stream(out_len=2, max_new=20, pos=10, budget=(10, 99, [99]))
    assert sched._spec_ok(s_good)

    # Guard 1: s.force non-empty
    assert not sched._spec_ok(_dummy_stream(force=[99]))
    # Guard 2: s.open and len(out) + 4 >= budget[0]
    assert not sched._spec_ok(_dummy_stream(out_len=6, budget=(10, 99, [99])))
    s_closed = _dummy_stream(out_len=6, budget=(10, 99, [99]))
    s_closed.open = False
    assert sched._spec_ok(s_closed)
    # Guard 3: len(out) + 4 >= max_new
    assert not sched._spec_ok(_dummy_stream(out_len=6, max_new=10))
    # Guard 4: pos + 6 >= max_len (128)
    assert not sched._spec_ok(_dummy_stream(pos=122))
    assert sched._spec_ok(_dummy_stream(pos=121))

    # MtpPolicy active in B=1 and reacts to EMA drop
    det_pol.start_stream(s_good)
    assert det_pol.beats_plain([s_good], margin=1.0)  # 2.5/20 > 1/10
    det_pol.update_stream(s_good, 1)  # 1.75
    assert not det_pol.beats_plain([s_good], margin=1.0)  # 1.75/20 < 1/10
    assert not det_pol.beats_plain([s_good], margin=0.9)  # 1.75/20 < 0.9/10


# ---------------------------------------------------------------------------
# 6. Full Scheduler integration (concurrent batching, MTP parity, prefix reuse,
#    thinking budget, max_queue, max_wait_s, mid-prefill cancellation)
# ---------------------------------------------------------------------------


def test_scheduler_continuous_batching_mtp_prefix_budget_and_cancellation() -> None:
    """End-to-end Scheduler verification on TP=8 virtual CPU."""
    _require_8_devices()
    mesh = make_mesh(shape=(4, 2))
    cfg = _mini_tp8_cfg(weight_dtype="w8a16", kv_dtype="int8", gdn_backend="pallas", snap_chunk=32, max_len=128)
    params, specs = init_random_params(cfg, seed=107, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    sys_prefix = [201, 202]
    im_end_nl = [203, 204]
    sys_end_fn = lambda p: find_system_end(p, system_prefix_ids=sys_prefix, im_end_nl_ids=im_end_nl, base_min=10)

    prompt_a = sys_prefix + [10, 11, 12, 13, 14, 15, 16, 17] + im_end_nl + [30, 31, 32, 33]  # sys_end=12, len=16
    prompt_b = sys_prefix + [10, 11, 12, 13, 14, 15, 16, 17] + im_end_nl + [40, 41, 42, 43, 44, 45]  # shares sys=12

    # 1. Plain greedy reference (spec=None)
    sched_plain = Scheduler(
        eng,
        stop_ids=(0,),
        max_streams=2,
        max_sets=2,
        prefill_buckets=(16, 32),
        snap_host_gb=0.0,
        spec=None,
        seed=0,
        log=lambda *_: None,
    )
    sched_plain.start()
    try:
        r_ref_a = sched_plain.submit(Request(prompt_a, max_new=10, temperature=0.0, top_p=1.0, top_k=0))
        r_ref_b = sched_plain.submit(Request(prompt_b, max_new=10, temperature=0.0, top_p=1.0, top_k=0))
        assert r_ref_a.done.wait(timeout=60) and r_ref_b.done.wait(timeout=60)
        assert r_ref_a.error is None and r_ref_b.error is None
        ref_a = list(r_ref_a.out)
        ref_b = list(r_ref_b.out)
        assert len(ref_a) >= 1 and len(ref_b) >= 1
    finally:
        sched_plain.stop()

    # 2. MTP-enabled Scheduler (forced fast MTP costs so MTP always runs for B=1 and B=2)
    fast_mtp = MtpPolicy(costs={1: (1.0, 10.0), 2: (1.0, 10.0)}, prior=2.6, hold=4)
    state: dict[str, Any] = {}
    sched = Scheduler(
        eng,
        stop_ids=(0,),
        max_streams=2,
        max_sets=2,
        max_queue=2,
        max_wait_s=30.0,
        prefill_buckets=(16, 32),
        system_end=sys_end_fn,
        snap_host_gb=0.1,
        base_min=10,
        snap_min=8,
        spec=fast_mtp,
        seed=0,
        log=lambda *_: None,
        state=state,
    )
    sched.warmup(batch_sizes=(1,), calibrate_mtp=True, measure_steps=1)
    assert 1 in fast_mtp.costs
    # Re-apply deterministic fast MTP costs so MTP runs predictably on virtual CPU
    fast_mtp.costs = {1: (1.0, 10.0), 2: (1.0, 10.0)}
    sched.start()
    try:
        # 2a. B=1 MTP greedy parity + system prompt pinning
        r1 = sched.submit(Request(prompt_a, max_new=10, temperature=0.0, top_p=1.0, top_k=0))
        assert r1.done.wait(timeout=60)
        assert r1.error is None
        assert r1.out == ref_a
        assert state.get("mtp_steps", 0) > 0
        assert state.get("snap_pins", 0) == 1  # System prompt [0:12] pinned!

        # 2b. Multi-turn continuation extending r1 from LIVE HBM (exact backbone-fed IDs!)
        turn2_prompt = prompt_a + r1.out + [55, 56]
        r2 = sched.submit(Request(turn2_prompt, max_new=6, temperature=0.0, top_p=1.0, top_k=0))
        assert r2.done.wait(timeout=60)
        assert r2.error is None
        # Backbone saw prompt_a + r1.out[:-1] (last emitted token is unfed!)
        assert r2.reused == len(prompt_a) + len(r1.out) - 1
        assert state.get("prefix_hits", 0) >= 1

        # 2c. Branching conversation B shares ONLY the pinned system prompt (reused from SnapStore!)
        r_branch = sched.submit(Request(prompt_b, max_new=10, temperature=0.0, top_p=1.0, top_k=0))
        assert r_branch.done.wait(timeout=60)
        assert r_branch.error is None
        assert r_branch.reused == 12
        assert r_branch.out == ref_b
        assert state.get("snap_hits", 0) >= 1

        # 2c-bis. max(best_live, best_snap): evict longer turn2 from live -> SnapStore while keeping a
        # shorter live prefix (prompt_a[:14]); turn3 MUST pick the longer parked SnapStore match!
        r_short = sched.submit(Request(prompt_a[:14], max_new=1, temperature=0.0, top_p=1.0, top_k=0))
        assert r_short.done.wait(timeout=60)
        assert r_short.error is None
        turn3_prompt = turn2_prompt + r2.out + [70, 71]
        expected_snap_k = len(turn2_prompt) + len(r2.out) - 1
        snap_hits_before = state.get("snap_hits", 0)
        r_turn3 = sched.submit(Request(turn3_prompt, max_new=3, temperature=0.0, top_p=1.0, top_k=0))
        assert r_turn3.done.wait(timeout=60)
        assert r_turn3.error is None
        assert r_turn3.reused == expected_snap_k > 14
        assert state.get("snap_hits", 0) == snap_hits_before + 1

        # 2d. Concurrent B=2 heterogeneous batching (different lengths + greedy)
        sched.pause()
        r_c1 = sched.submit(Request(prompt_a, max_new=10, temperature=0.0, top_p=1.0, top_k=0))
        r_c2 = sched.submit(Request(prompt_b, max_new=10, temperature=0.0, top_p=1.0, top_k=0))
        sched.resume()
        assert r_c1.done.wait(timeout=60) and r_c2.done.wait(timeout=60)
        assert r_c1.error is None and r_c2.error is None
        assert r_c1.out == ref_a and r_c2.out == ref_b

        # 2e. Thinking budget forces `forced_ids` cleanly (exiting MTP before budget boundary)
        think_end_id = next(t for t in range(250, 256) if t not in ref_a[:2])
        forced_seq = [249, think_end_id, 248]
        r_bud = sched.submit(
            Request(
                prompt_a,
                max_new=9,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                budget=(2, think_end_id, forced_seq),
            )
        )
        assert r_bud.done.wait(timeout=60)
        assert r_bud.error is None
        assert r_bud.out[2 : 2 + len(forced_seq)] == forced_seq

        # 2f. Atomic max_queue=2 rejection (QueueFullError -> "queue_full") while paused
        assert sched.pause(timeout=10.0)
        q1 = sched.submit(Request(prompt_a, max_new=2, temperature=0.0, top_p=1.0, top_k=0))
        q2 = sched.submit(Request(prompt_b, max_new=2, temperature=0.0, top_p=1.0, top_k=0))
        q3 = sched.submit(Request(prompt_a, max_new=2, temperature=0.0, top_p=1.0, top_k=0))
        assert q3.done.is_set()
        assert isinstance(q3.error, QueueFullError)
        assert q3.stop_reason == "queue_full"
        q1.cancel()
        q2.cancel()
        sched.resume()
        assert q1.done.wait(timeout=10) and q2.done.wait(timeout=10)
        assert q1.stop_reason == "cancelled" and q2.stop_reason == "cancelled"

        # 2g. Mid-prefill cancellation frees caches cleanly (multi-chunk prompt_long > piece=32)
        long_prompt = list(range(1, 70))  # 3 chunks of 32/32/5
        cancel_triggered = threading.Event()
        orig_prefill = eng.prefill_piece
        chunk_calls = 0

        def _cancelling_prefill(cache, tokens, pos, valid_len, *, mode="auto"):
            nonlocal chunk_calls
            chunk_calls += 1
            res = orig_prefill(cache, tokens, pos, valid_len, mode=mode)
            if chunk_calls == 1:
                r_cancel.cancel()
                cancel_triggered.set()
            return res

        r_cancel = Request(long_prompt, max_new=5, temperature=0.0, top_p=1.0, top_k=0)
        eng.prefill_piece = _cancelling_prefill  # type: ignore[method-assign]
        try:
            sched.submit(r_cancel)
            assert r_cancel.done.wait(timeout=60)
        finally:
            eng.prefill_piece = orig_prefill  # type: ignore[method-assign]
        assert cancel_triggered.is_set()
        assert chunk_calls == 1  # Stopped immediately after chunk 0!
        assert r_cancel.stop_reason == "cancelled"
        assert r_cancel.error is None
        assert len(sched.active) == 0

        # 2h. Queue timeout (max_wait_s)
        sched_to = Scheduler(
            eng,
            stop_ids=(0,),
            max_streams=1,
            max_sets=1,
            max_queue=4,
            max_wait_s=0.05,
            prefill_buckets=(16, 32),
            snap_host_gb=0.0,
            log=lambda *_: None,
        )
        # Keep scheduler blocked with a fake active stream so pending item sits past max_wait_s
        sched_to.start()
        try:
            assert sched_to.pause(timeout=10.0)
            r_to = sched_to.submit(Request(prompt_a, max_new=2, temperature=0.0, top_p=1.0, top_k=0))
            time.sleep(0.08)
            sched_to.resume()
            assert r_to.done.wait(timeout=10.0)
            assert isinstance(r_to.error, QueueTimeoutError)
            assert r_to.stop_reason == "queue_timeout"
        finally:
            sched_to.stop()
    finally:
        sched.stop()
        assert sched._grave is None
        assert len(sched.live) == 0 and len(sched.active) == 0


# ---------------------------------------------------------------------------
# 7. Phase 4 Hardening Tests (P0/P1/SEC/CAL/TST audit remediations)
# ---------------------------------------------------------------------------


def test_aot_error_paths_corrupt_multidir_str_readdirs_flags_and_flatbuffers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify corrupt .jaxexp fallback, multi-read_dirs, str read_dirs guard, export cleanup, and flags when context=None."""
    pytest.importorskip("flatbuffers")
    dir_good = tmp_path / "good"
    dir_bad = tmp_path / "bad"
    dir_bad.mkdir()

    # 1. Export valid file into dir_good; check XProf function naming uses program name (not '_fn')
    c_write = AOTDiskCache(write_dir=dir_good, log=lambda *_: None)
    fn_good = c_write.jit(lambda x: x + 3, "my_named_prog")
    np.testing.assert_array_equal(np.asarray(fn_good(jnp.arange(4, dtype=jnp.int32))), [3, 4, 5, 6])
    assert fn_good.origin == "exported"
    exported_files = list(dir_good.glob(f"*{aot.EXT}"))
    assert len(exported_files) == 1
    fname = exported_files[0].name

    # 2. Corrupt file in dir_bad[0] falls through cleanly to valid file in dir_good[1]
    (dir_bad / fname).write_bytes(b"corrupted-not-flatbuffers")
    c_multi = AOTDiskCache(write_dir=None, read_dirs=[dir_bad, dir_good], log=lambda *_: None)
    fn_multi = c_multi.jit(lambda x: x + 3, "my_named_prog")
    np.testing.assert_array_equal(np.asarray(fn_multi(jnp.arange(4, dtype=jnp.int32))), [3, 4, 5, 6])
    assert fn_multi.origin == "loaded"
    assert c_multi.stats["loaded"] == 1

    # 3. Single string read_dirs="/path" MUST NOT split into individual characters!
    c_str = AOTDiskCache(write_dir=None, read_dirs=str(dir_good), log=lambda *_: None)
    assert c_str.read_dirs == (str(dir_good),)
    fn_str = c_str.jit(lambda x: x + 3, "my_named_prog")
    np.testing.assert_array_equal(np.asarray(fn_str(jnp.arange(4, dtype=jnp.int32))), [3, 4, 5, 6])
    assert fn_str.origin == "loaded"

    # 4. Read-only miss falls back to plain jax.jit ("traced")
    c_ro_miss = AOTDiskCache(write_dir=None, read_dirs=[dir_bad], log=lambda *_: None)
    fn_miss = c_ro_miss.jit(lambda x: x + 9, "missing_prog")
    np.testing.assert_array_equal(np.asarray(fn_miss(jnp.arange(3, dtype=jnp.int32))), [9, 10, 11])
    assert fn_miss.origin == "traced"

    # 5. Export failure cleans up temp file and falls back to plain jax.jit
    from jax import export as jex

    dir_fail = tmp_path / "fail"
    c_fail = AOTDiskCache(write_dir=dir_fail, log=lambda *_: None)
    orig_export = jex.export

    def _boom_export(*_a, **_kw):
        raise RuntimeError("simulated export failure")

    monkeypatch.setattr(jex, "export", _boom_export)
    try:
        fn_fb = c_fail.jit(lambda x: x * 5, "boom_prog")
        np.testing.assert_array_equal(np.asarray(fn_fb(jnp.array([1, 2], dtype=jnp.int32))), [5, 10])
        assert fn_fb.origin == "traced"
        assert c_fail.stats["failed"] == 1
        assert list(dir_fail.glob("*.tmp")) == []
    finally:
        monkeypatch.setattr(jex, "export", orig_export)

    # 6. context=None STILL incorporates uppercase module flags into hash
    import engine.pallas_gdn as pg

    dir_flags = tmp_path / "flags"
    c_fl = AOTDiskCache(write_dir=dir_flags, context=None, log=lambda *_: None)
    monkeypatch.setattr(pg, "AOT_FLAG_TEST", "v1", raising=False)
    f1 = c_fl.jit(lambda x: x + 1, "flag_prog")
    _ = f1(jnp.array([1], dtype=jnp.int32))
    monkeypatch.setattr(pg, "AOT_FLAG_TEST", "v2", raising=False)
    f2 = c_fl.jit(lambda x: x + 1, "flag_prog")
    _ = f2(jnp.array([1], dtype=jnp.int32))
    assert c_fl.stats["exported"] == 2 and c_fl.stats["loaded"] == 0

    # 7. Missing flatbuffers degrades cleanly to inactive and clears _programs
    orig_import = __import__

    def _block_flatbuffers(name, *args, **kwargs):
        if name == "flatbuffers":
            raise ImportError("blocked for test")
        return orig_import(name, *args, **kwargs)

    c_fb = AOTDiskCache(write_dir=dir_good, log=lambda *_: None)
    _ = c_fb.jit(lambda x: x, "before_block")
    assert len(c_fb._programs) == 1
    monkeypatch.setattr("builtins.__import__", _block_flatbuffers)
    c_fb.configure(write_dir=dir_good)
    assert not c_fb.active
    assert len(c_fb._programs) == 0


def test_strip_prompt_noise_linear_time_no_redos() -> None:
    """Verify SEC-001 fix: O(N) stripping immune to polynomial ReDoS on 40k+ spaces."""
    adversarial = (" " * 40_000) + "<total_tokens>unclosed_tag_without_end"
    t0 = time.perf_counter()
    out = strip_prompt_noise(adversarial)
    dt = time.perf_counter() - t0
    assert out == adversarial
    assert dt < 0.05, f"strip_prompt_noise took {dt:.3f}s (possible ReDoS regression)"

    # Exact parity on valid adjacent whitespace & multiple tags
    s = "hello   <total_tokens>10 / 200</total_tokens>  \n  world<total_tokens>20</total_tokens>!"
    assert strip_prompt_noise(s) == "helloworld!"


def test_snapstore_pinned_protection_precheck_and_has_mtp_false() -> None:
    """Verify SnapStore O(1) oversized pre-check, pinned/protected_key safety, and has_mtp=False."""
    _require_8_devices()
    mesh = make_mesh(shape=(4, 2))
    cfg = _mini_tp8_cfg(weight_dtype="bf16", kv_dtype="int8", num_nextn_predict_layers=0, snap_chunk=32, max_len=128)
    params, specs = init_random_params(cfg, seed=113, mesh=mesh, has_mtp=False)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, topk_chunk_size=128)
    assert not eng.has_mtp

    c_src = eng.alloc_cache()
    c_rst = None
    try:
        p = np.arange(1, 36, dtype=np.int32)
        _ = eng.prefill_piece(c_src, p[:32], pos=0, valid_len=32)
        b32 = np.zeros((32,), dtype=np.int32)
        b32[:3] = p[32:]
        _ = eng.prefill_piece(c_src, b32, pos=32, valid_len=3)

        # 1. O(1) oversized pre-check skips TPU snapshot_chunk completely!
        snap_calls = 0
        orig_snap = eng.snapshot_chunk

        def _spy_snap(cache, idx):
            nonlocal snap_calls
            snap_calls += 1
            return orig_snap(cache, idx)

        eng.snapshot_chunk = _spy_snap  # type: ignore[method-assign]
        tiny_store = SnapStore(eng, max_bytes=16, log=lambda *_: None)
        assert tiny_store.park(p.tolist(), c_src, pos=35) is None
        assert snap_calls == 0
        eng.snapshot_chunk = orig_snap  # type: ignore[method-assign]

        # 2. has_mtp=False park + restore + bit-exact continuation
        est_1chunk = SnapStore(eng, max_bytes=10_000_000).estimate_entry_bytes(10)
        store = SnapStore(eng, max_bytes=int(est_1chunk * 2.1), log=lambda *_: None)
        e_nm = store.park(p[:10].tolist(), c_src, pos=10, pinned=False)
        assert e_nm is not None and e_nm.h_carry is None
        # Upgrade pinned=False -> True on re-park
        e_up = store.park(p[:10].tolist(), c_src, pos=10, pinned=True)
        assert e_up is e_nm and e_nm.pinned

        # 3. Unpinned insertion NEVER evicts pinned entries when budget is full (P1-3)
        e_pin2 = store.park([5] * 10, c_src, pos=10, pinned=True)
        assert e_pin2 is not None
        e_unpinned_denied = store.park([9] * 10, c_src, pos=10, pinned=False)
        assert e_unpinned_denied is None
        assert e_nm.ids in store.entries and e_pin2.ids in store.entries

        # 4. protected_key prevents self-eviction of unpinned entry (P0-3 / CAL-001)
        store_prot = SnapStore(eng, max_bytes=int(est_1chunk * 1.5), log=lambda *_: None)
        e_keep = store_prot.park([11] * 10, c_src, pos=10, pinned=False)
        assert e_keep is not None
        e_blocked = store_prot.park([22] * 10, c_src, pos=10, pinned=False, protected_key=e_keep.ids)
        assert e_blocked is None
        assert e_keep.ids in store_prot.entries

        # 5. has_mtp=False restore produces bit-exact logits
        c_rst = store.restore(e_nm)
        assert c_rst["mtp_kv"] is None and c_rst["h_carry"] is None
        z_src = eng.prefill_piece(c_src, np.array([15] + [0] * 15, dtype=np.int32), pos=10, valid_len=1)
        z_rst = eng.prefill_piece(c_rst, np.array([15] + [0] * 15, dtype=np.int32), pos=10, valid_len=1)
        np.testing.assert_array_equal(np.asarray(z_src), np.asarray(z_rst))
    finally:
        delete_cache(c_src)
        if c_rst is not None:
            delete_cache(c_rst)


def test_mtp_policy_hysteresis_hold_stay_probe_and_hbm_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Scheduler._use_mtp_for_batch (hold/stay/probe/reset) and P0-2 HBM warmup batch capping."""
    _require_8_devices()
    mesh = make_mesh(shape=(4, 2))
    cfg = _mini_tp8_cfg(weight_dtype="bf16", kv_dtype="bf16")
    params, specs = init_random_params(cfg, seed=121, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    # Break-even at 2.0 tok/step (mtp=20ms, plain=10ms); stay=0.9 -> drops below 1.8
    pol = MtpPolicy(costs={1: (20.0, 10.0), 2: (20.0, 10.0)}, prior=2.5, alpha=1.0, hold=2, stay=0.9, probe=2)
    sched = Scheduler(eng, stop_ids=(0,), max_streams=2, spec=pol, prefill_buckets=(16, 32), snap_host_gb=0.0)

    s1 = _Stream(Request([1, 2, 3], max_new=30), {}, pos=3, fed=[1, 2, 3], tok=4, max_new=30)
    # 1. Enters MTP (prior 2.5 > 2.0), sets hold=2
    assert sched._use_mtp_for_batch([s1])
    sched._mtp_batch = {"streams": [s1], "drafts": None, "cand": None, "q": None}
    # Drop EMA to 1.0 (< 1.8 stay): MUST stay in MTP for `hold=2` steps!
    pol.update_stream(s1, 1)
    assert sched._use_mtp_for_batch([s1])  # hold 2 -> 1 (>= 0)
    assert sched._use_mtp_for_batch([s1])  # hold 1 -> 0 (>= 0)
    # Next step: hold 0 -> -1 and 1.0 < 1.8 -> drops to plain!
    assert not sched._use_mtp_for_batch([s1])
    sched._mtp_batch = None
    assert sched._mtp_skip == 1
    assert not sched._use_mtp_for_batch([s1])  # skip 1 -> 2
    assert sched._mtp_skip == 2
    # Now skip >= probe(2) -> probes MTP once!
    assert sched._use_mtp_for_batch([s1])

    # 2. P0-2 HBM batch capping simulation for 27B production footprints on v5e-8 (16.9 GB)
    from engine.scheduler import _cap_batch_sizes_for_hbm

    class _FakeEng:
        def __init__(self, kv_dtype: str, weight_dtype: str):
            self.cfg = Cfg(kv_dtype=kv_dtype, weight_dtype=weight_dtype)
            self.mesh = mesh
            self.has_mtp = True
            self.act_dtype = jnp.bfloat16

    # bf16 weights (6.88 GB) -> ~10.0 GB free, 1 set = 4.58 GB + 1.50 GB margin -> max_fit = 1!
    monkeypatch.setattr("engine.scheduler.free_gb_chip0", lambda _d0: 10.0)
    assert _cap_batch_sizes_for_hbm(_FakeEng("bf16", "bf16"), [1, 2, 3, 4], hbm_margin_gb=1.50) == [1]
    # W8A16 weights (3.82 GB) -> ~13.0 GB free, bf16 KV (4.58 GB) -> (13.0 - 1.5)/4.58 = 2 -> [1, 2]!
    monkeypatch.setattr("engine.scheduler.free_gb_chip0", lambda _d0: 13.0)
    assert _cap_batch_sizes_for_hbm(_FakeEng("bf16", "w8a16"), [1, 2, 3, 4], hbm_margin_gb=1.50) == [1, 2]
    # W8A16 + int8 KV (2.34 GB) -> (13.0 - 1.5)/2.34 = 4 -> [1, 2, 3, 4]!
    assert _cap_batch_sizes_for_hbm(_FakeEng("int8", "w8a16"), [1, 2, 3, 4], hbm_margin_gb=1.50) == [1, 2, 3, 4]


def test_scheduler_hardening_validation_deadlock_self_eviction_budget_and_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SEC-002/004, P0-1/3/4/5, CAL-001/003, and error recovery on TP=8 Scheduler."""
    _require_8_devices()
    mesh = make_mesh(shape=(4, 2))
    cfg = _mini_tp8_cfg(weight_dtype="bf16", kv_dtype="int8", snap_chunk=32, max_len=128)
    params, specs = init_random_params(cfg, seed=131, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    # 1. max_queue=0 rejected upfront (SEC-004)
    with pytest.raises(ValueError, match="max_queue"):
        Scheduler(eng, max_queue=0)

    # 2. Request validation in submit() + re-entrant on_done does NOT deadlock (SEC-002 / SEC-004)
    reentrant_called = threading.Event()
    sched = Scheduler(
        eng,
        stop_ids=(0,),
        max_streams=1,
        max_sets=1,
        max_queue=1,
        prefill_buckets=(16, 32),
        snap_host_gb=0.0,
        log=lambda *_: None,
    )
    sched.start()
    try:
        bad_reqs = [
            Request([], max_new=2),
            Request([1, 2], max_new=0),
            Request([1] * 127, max_new=2),
            Request([1, 2], max_new=2, temperature=float("nan")),
            Request([1, 2], max_new=2, top_p=1.5),
            Request([1, 2], max_new=2, top_p=-0.1),
            Request([1, 2], max_new=2, top_k=-1),
            Request([1, cfg.vocab_size], max_new=2),
        ]
        for br in bad_reqs:
            sched.submit(br)
            assert br.done.is_set() and isinstance(br.error, ValueError)

        with pytest.raises(ValueError, match="budget"):
            Request([1, 2], max_new=2, budget=(1, 2))  # type: ignore[arg-type]

        # Re-entrant on_done calling sched.submit() during QueueFullError must NOT deadlock!
        assert sched.pause(timeout=10.0)
        q_hold = sched.submit(Request([1, 2, 3], max_new=2, temperature=0.0, top_p=1.0, top_k=0))
        nested_res: list[Request] = []

        def _reentrant_on_done() -> None:
            # Calls submit() which acquires self.cond — would deadlock if _fail ran inside self.cond!
            nested_res.append(sched.submit(Request([1, 2], max_new=2, temperature=0.0, top_p=1.0, top_k=0)))
            reentrant_called.set()

        q_full = sched.submit(
            Request([1, 2, 3], max_new=2, temperature=0.0, top_p=1.0, top_k=0, on_done=_reentrant_on_done)
        )
        assert reentrant_called.is_set()
        assert isinstance(q_full.error, QueueFullError)
        assert len(nested_res) == 1 and isinstance(nested_res[0].error, QueueFullError)
        q_hold.cancel()
        sched.resume()
        assert q_hold.done.wait(timeout=10.0)

        # 3. P0-5 / CAL-003: budget whose forced_ids OMITS think_end_id triggers STRICTLY ONCE (no infinite loop!)
        r_once = sched.submit(
            Request([5, 6, 7, 8], max_new=8, temperature=0.0, top_p=1.0, top_k=0, budget=(2, 255, [253, 254]))
        )
        assert r_once.done.wait(timeout=30.0)
        assert r_once.error is None
        assert r_once.out[2:4] == [253, 254]
        assert r_once.out[4:6] != [253, 254]  # Did NOT loop!

        # 4. Survival after _admit error and _safe_step error + on_token error isolation (TST-001)
        orig_prefill = eng.prefill_piece
        fail_once = [True]

        def _boom_admit(*a, **kw):
            if fail_once[0]:
                fail_once[0] = False
                raise RuntimeError("injected admit failure")
            return orig_prefill(*a, **kw)

        eng.prefill_piece = _boom_admit  # type: ignore[method-assign]
        try:
            r_bad_admit = sched.submit(Request([9, 10, 11], max_new=3, temperature=0.0, top_p=1.0, top_k=0))
            assert r_bad_admit.done.wait(timeout=30.0)
            assert isinstance(r_bad_admit.error, RuntimeError) and r_bad_admit.stop_reason == "error"
        finally:
            eng.prefill_piece = orig_prefill  # type: ignore[method-assign]

        # Scheduler MUST still be alive and serve a healthy request!
        r_healthy = sched.submit(Request([9, 10, 11], max_new=3, temperature=0.0, top_p=1.0, top_k=0))
        assert r_healthy.done.wait(timeout=30.0)
        assert r_healthy.error is None and len(r_healthy.out) == 3

        # on_token exception cancels cleanly without crashing Scheduler
        r_tok_err = sched.submit(
            Request(
                [9, 10, 11],
                max_new=5,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                on_token=lambda _t: (_ for _ in ()).throw(RuntimeError("client closed")),
            )
        )
        assert r_tok_err.done.wait(timeout=30.0)
        assert r_tok_err.stop_reason == "cancelled"
    finally:
        sched.stop()

    # Post-stop submit fails cleanly outside lock
    r_after = sched.submit(Request([1, 2], max_new=2))
    assert r_after.done.is_set() and r_after.stop_reason == "error"

    # 5. CAL-001 / P0-3 + P0-1: tight SnapStore protects matched snap during _make_room AND submit() is non-blocking during park()
    est_1 = SnapStore(eng, max_bytes=10_000_000).estimate_entry_bytes(10)
    tight_snaps = SnapStore(eng, max_bytes=int(est_1 * 1.5), log=lambda *_: None)
    sched_tight = Scheduler(
        eng,
        stop_ids=(0,),
        max_streams=1,
        max_sets=1,
        max_queue=4,
        prefill_buckets=(16, 32),
        snaps=tight_snaps,
        snap_min=8,
        log=lambda *_: None,
    )
    sched_tight.start()
    try:
        # Turn A parked when Turn B enters live
        pa = list(range(10, 22))
        pb = list(range(50, 62))
        ra = sched_tight.submit(Request(pa, max_new=2, temperature=0.0, top_p=1.0, top_k=0))
        assert ra.done.wait(timeout=30.0)
        rb = sched_tight.submit(Request(pb, max_new=2, temperature=0.0, top_p=1.0, top_k=0))
        assert rb.done.wait(timeout=30.0)
        # Now pa+ra[:-1] is parked in tight_snaps (size 1 chunk) and pb+rb[:-1] is in live!
        assert len(tight_snaps.entries) == 1

        # Verify submit() does NOT block while snaps.park() executes (P0-1 / REN-001)
        in_park = threading.Event()
        release_park = threading.Event()
        orig_park = tight_snaps.park

        def _slow_park(*a, **kw):
            in_park.set()
            release_park.wait(timeout=10.0)
            return orig_park(*a, **kw)

        monkeypatch.setattr(tight_snaps, "park", _slow_park)
        # Turn A2 matches parked Turn A (length 13), forcing _make_room() to park live Turn B!
        # Previously this caused KeyError / self-eviction of Turn A (CAL-001 / P0-3) AND held self.cond!
        pa2 = pa + ra.out + [90, 91]
        ra2 = sched_tight.submit(Request(pa2, max_new=2, temperature=0.0, top_p=1.0, top_k=0))
        assert in_park.wait(timeout=15.0)
        # While engine thread is blocked inside snaps.park(), submit() MUST return immediately (not blocked on self.cond)!
        t_sub = time.perf_counter()
        r_concurrent = sched_tight.submit(Request([3, 4, 5], max_new=1, temperature=0.0, top_p=1.0, top_k=0))
        assert (time.perf_counter() - t_sub) < 0.2
        r_concurrent.cancel()
        release_park.set()

        assert ra2.done.wait(timeout=30.0)
        assert ra2.error is None
        assert ra2.reused == len(pa) + len(ra.out) - 1
    finally:
        sched_tight.stop()

