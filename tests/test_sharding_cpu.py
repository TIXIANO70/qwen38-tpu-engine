"""Phase 3 2D ('kv', 'rep') sharding tests: TP=8 vs TP=1, embed_lookup OOB safety, all_gather_tp, SnapStore chunks."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

from engine.config import Cfg
from engine.engine import (
    DeviceSampler,
    Qwen38Engine,
    all_gather_tp,
    chip_rank,
    delete_cache,
    embed_lookup,
    make_mesh,
)
from engine.weights import init_random_params, load_weights
from tests.test_weights_loader import _build_hf_tensors, _write_safetensors


def _require_8_devices() -> None:
    if len(jax.devices()) < 8:
        pytest.skip("Requires 8 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=8)")


def _mini_tp8_cfg(**overrides) -> Cfg:
    base = {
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


def test_chip_rank_all_gather_tp_and_embed_lookup_oob_safety() -> None:
    """Verify row-major chip_rank (0..7), all_gather_tp ordering, and OOB-immune embed_lookup."""
    _require_8_devices()
    mesh = make_mesh(shape=(4, 2))

    # 1. chip_rank & all_gather_tp ordering
    ranks_out = jax.jit(
        jax.shard_map(
            lambda: all_gather_tp(chip_rank()[None], axis=0),
            mesh=mesh,
            in_specs=(),
            out_specs=P(),
            check_vma=False,
        )
    )()
    np.testing.assert_array_equal(np.asarray(ranks_out), np.arange(8, dtype=np.int32))

    # 2. embed_lookup across all 8 vocab shards + out-of-range sentinels (-1, V, V+99)
    vocab_size, d_model = 256, 32
    rng = np.random.default_rng(13)
    embed_np = (rng.standard_normal((vocab_size, d_model)).astype(np.float32) * 0.5).astype(ml_dtypes.bfloat16)
    embed_sharded = jax.device_put(jnp.asarray(embed_np), NamedSharding(mesh, P(("kv", "rep"), None)))

    # Pick tokens hitting every single chip 0..7 plus OOB negative & high indices
    toks_valid = np.array([0, 31, 32, 65, 100, 128, 175, 224, 255], dtype=np.int32)
    toks_oob = np.array([-5, -1, 256, 300], dtype=np.int32)
    all_toks = np.concatenate([toks_valid, toks_oob])
    toks_dev = jax.device_put(jnp.asarray(all_toks), NamedSharding(mesh, P()))

    out = jax.jit(
        jax.shard_map(
            embed_lookup,
            mesh=mesh,
            in_specs=(P(), P(("kv", "rep"), None)),
            out_specs=P(),
            check_vma=False,
        )
    )(toks_dev, embed_sharded)

    out_np = np.asarray(out.astype(jnp.float32))
    np.testing.assert_array_equal(out_np[: len(toks_valid)], embed_np[toks_valid].astype(np.float32))
    np.testing.assert_array_equal(out_np[len(toks_valid) :], 0.0)


@pytest.mark.parametrize("weight_dtype", ["bf16", "w8a16"])
@pytest.mark.parametrize("kv_dtype", ["bf16", "int8"])
def test_engine_tp8_matches_tp1_prefill_decode_and_snapshot(
    tmp_path: Path, weight_dtype: str, kv_dtype: str
) -> None:
    """Verify full Qwen38Engine equivalence between TP=1 and TP=8 (prefill, decode, MTP, snapshot/restore)."""
    _require_8_devices()
    cfg = _mini_tp8_cfg(weight_dtype=weight_dtype, kv_dtype=kv_dtype)
    tensors = _build_hf_tensors(cfg, prefix="model.language_model.", include_visual=False, include_mtp=True, seed=7)
    _write_safetensors(tmp_path / "model.safetensors", tensors)

    mesh_1 = make_mesh(devices=jax.devices()[:1], shape=(1, 1))
    mesh_8 = make_mesh(devices=jax.devices()[:8], shape=(4, 2))
    p1, s1 = load_weights(tmp_path, cfg, mesh=mesh_1)
    p8, s8 = load_weights(tmp_path, cfg, mesh=mesh_8)

    eng1 = Qwen38Engine(cfg, p1, s1, mesh_1, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)
    eng8 = Qwen38Engine(cfg, p8, s8, mesh_8, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    c1 = eng1.alloc_cache()
    c8 = eng8.alloc_cache()
    try:
        prompt = np.array([3, 17, 42, 99, 128, 200, 251, 11, 5], dtype=np.int32)
        bucket = np.zeros((32,), dtype=np.int32)
        bucket[: len(prompt)] = prompt

        z1 = eng1.prefill_piece(c1, bucket, pos=0, valid_len=len(prompt))
        z8 = eng8.prefill_piece(c8, bucket, pos=0, valid_len=len(prompt))

        z1_np = np.asarray(z1)
        z8_np = np.asarray(z8)
        assert z1_np.shape == z8_np.shape == (1, cfg.vocab_size)
        rel_err = float(np.linalg.norm(z8_np - z1_np) / np.linalg.norm(z1_np))
        assert rel_err < 2.5e-2, f"TP=8 vs TP=1 prefill logits rel_err={rel_err:.5f}"

        # Greedy first token + 4 teacher-forced decode steps: check hidden state & post-decode logits equivalence
        samp1 = DeviceSampler(temperature=0.0, top_p=1.0, top_k=0, seed=0)
        samp8 = DeviceSampler(temperature=0.0, top_p=1.0, top_k=0, seed=0)
        t_cur = eng1.sample_first_token(z1, samp1)
        t8_0 = eng8.sample_first_token(z8, samp8)
        assert t_cur == t8_0

        pos = len(prompt)
        for step in range(4):
            t1_next = int(eng1.decode_rows([c1], [t_cur], [pos], samp1)[0])
            t8_next = int(eng8.decode_rows([c8], [t_cur], [pos], samp8)[0])
            hc1 = np.asarray(c1["h_carry"].astype(jnp.float32))
            hc8 = np.asarray(c8["h_carry"].astype(jnp.float32))
            hc_rel = float(np.linalg.norm(hc8 - hc1) / np.linalg.norm(hc1))
            assert hc_rel < 3.0e-2, f"step {step} h_carry TP=8 vs TP=1 rel_err={hc_rel:.5f}"
            if weight_dtype == "bf16":
                assert t1_next == t8_next
            t_cur = t1_next
            pos += 1

        # Verify post-decode single-token logits equivalence between TP=1 and TP=8
        z1_post_dev = eng1.prefill_piece(c1, np.array([t_cur], dtype=np.int32), pos=pos, valid_len=1)
        z8_post_dev = eng8.prefill_piece(c8, np.array([t_cur], dtype=np.int32), pos=pos, valid_len=1)
        z1_post = np.asarray(z1_post_dev)
        z8_post = np.asarray(z8_post_dev)
        post_rel = float(np.linalg.norm(z8_post - z1_post) / np.linalg.norm(z1_post))
        assert post_rel < 3.0e-2, f"post-decode TP=8 vs TP=1 logits rel_err={post_rel:.5f}"
        pos += 1
        t_next = eng8.sample_first_token(z8_post_dev, samp8)

        # Snapshot chunk 0 (non-donating!) and restore into a brand new TP=8 cache -> bit-exact next token
        sl0 = eng8.snapshot_chunk(c8, 0)
        # Source c8 must remain alive (NOT deleted by snapshot_chunk)
        for leaf in jax.tree_util.tree_leaves(c8["kv"]):
            assert not leaf.is_deleted()

        c8_restored = eng8.alloc_cache()
        try:
            eng8.restore_chunk(c8_restored, sl0, 0)
            c8_restored["gdn"] = jax.tree_util.tree_map(lambda a: a.copy(), c8["gdn"])
            c8_restored["h_carry"] = c8["h_carry"].copy()
            # Check restored KV slice 0 matches source bit-for-bit
            sl_check = eng8.snapshot_chunk(c8_restored, 0)
            for a_s, b_s in zip(jax.tree_util.tree_leaves(sl0), jax.tree_util.tree_leaves(sl_check), strict=True):
                np.testing.assert_array_equal(np.asarray(a_s), np.asarray(b_s))
            # Continuing decode on restored cache matches source cache bit-for-bit
            t_src = int(eng8.decode_rows([c8], [t_next], [pos], DeviceSampler(0.0, 1.0, 0, 0))[0])
            t_rst = int(eng8.decode_rows([c8_restored], [t_next], [pos], DeviceSampler(0.0, 1.0, 0, 0))[0])
            assert t_src == t_rst
        finally:
            delete_cache(c8_restored)
    finally:
        delete_cache(c1)
        delete_cache(c8)


def test_engine_tp8_matches_tp1_fp32_exact(tmp_path: Path) -> None:
    """Verify TP=8 vs TP=1 Qwen38Engine (via real load_weights permutations) matches to <1e-4 in fp32."""
    _require_8_devices()
    cfg = _mini_tp8_cfg(weight_dtype="bf16", kv_dtype="bf16")
    tensors = _build_hf_tensors(cfg, prefix="model.language_model.", include_visual=False, include_mtp=True, seed=19)
    _write_safetensors(tmp_path / "model.safetensors", tensors)

    mesh_1 = make_mesh(devices=jax.devices()[:1], shape=(1, 1))
    mesh_8 = make_mesh(devices=jax.devices()[:8], shape=(4, 2))
    p1_bf16, s1 = load_weights(tmp_path, cfg, mesh=mesh_1)
    p8_bf16, s8 = load_weights(tmp_path, cfg, mesh=mesh_8)

    p1_f32 = jax.tree_util.tree_map(
        lambda a: jax.device_put(np.asarray(a, dtype=np.float32), a.sharding),
        p1_bf16,
    )
    p8_f32 = jax.tree_util.tree_map(
        lambda a: jax.device_put(np.asarray(a, dtype=np.float32), a.sharding),
        p8_bf16,
    )
    eng1 = Qwen38Engine(cfg, p1_f32, s1, mesh_1, act_dtype=jnp.float32, n_cand_target=128, topk_chunk_size=128)
    eng8 = Qwen38Engine(cfg, p8_f32, s8, mesh_8, act_dtype=jnp.float32, n_cand_target=128, topk_chunk_size=128)
    c1, c8 = eng1.alloc_cache(), eng8.alloc_cache()
    try:
        prompt = np.array([3, 17, 42, 99, 128, 200, 251, 11, 5], dtype=np.int32)
        bucket = np.zeros((32,), dtype=np.int32)
        bucket[: len(prompt)] = prompt
        z1 = eng1.prefill_piece(c1, bucket, pos=0, valid_len=len(prompt))
        z8 = eng8.prefill_piece(c8, bucket, pos=0, valid_len=len(prompt))
        z1_np, z8_np = np.asarray(z1), np.asarray(z8)
        rel_err = float(np.linalg.norm(z8_np - z1_np) / np.linalg.norm(z1_np))
        assert rel_err < 1e-4, f"fp32 TP=8 vs TP=1 prefill rel_err={rel_err:.6e}"

        s_1 = DeviceSampler(0.0, 1.0, 0, 0)
        s_8 = DeviceSampler(0.0, 1.0, 0, 0)
        t1 = eng1.sample_first_token(z1, s_1)
        t8 = eng8.sample_first_token(z8, s_8)
        assert t1 == t8
        pos = len(prompt)
        for _ in range(4):
            t1 = int(eng1.decode_rows([c1], [t1], [pos], s_1)[0])
            t8 = int(eng8.decode_rows([c8], [t8], [pos], s_8)[0])
            assert t1 == t8
            hc1 = np.asarray(c1["h_carry"])
            hc8 = np.asarray(c8["h_carry"])
            assert float(np.linalg.norm(hc8 - hc1) / np.linalg.norm(hc1)) < 1e-4
            pos += 1
    finally:
        delete_cache(c1)
        delete_cache(c8)


def test_aot_single_signature_spy_has_mtp_false_and_host_guards() -> None:
    """Enforce Phase 4 single-signature AOT contract, has_mtp=False paths, and host bounds validation."""
    _require_8_devices()
    mesh = make_mesh(devices=jax.devices()[:8], shape=(4, 2))
    cfg = _mini_tp8_cfg(weight_dtype="bf16", kv_dtype="int8")
    params, specs = init_random_params(cfg, seed=41, mesh=mesh, has_mtp=True)

    # Strict single-signature spy mimicking Phase 4 aot.py (fails on duplicate AOT names OR second signature!)
    registered: dict[str, tuple[tuple[int, ...], list[Any]]] = {}

    def aot_spy(fn, name: str, donate_argnums: tuple[int, ...] = ()):
        assert name not in registered, f"Duplicate AOT program name registered: {name!r}"
        compiled = jax.jit(fn, donate_argnums=donate_argnums)
        sigs: list[Any] = []
        registered[name] = (donate_argnums, sigs)

        def _wrapped(*args):
            sig = tuple(
                (a.shape, str(a.dtype), str(a.sharding)) if isinstance(a, jax.Array) else type(a).__name__
                for a in jax.tree_util.tree_leaves(args)
            )
            if not sigs:
                sigs.append(sig)
            else:
                assert sig == sigs[0], f"AOT program {name!r} called with a SECOND signature:\n  1st={sigs[0][:4]}\n  2nd={sig[:4]}"
            return compiled(*args)

        return _wrapped

    eng = Qwen38Engine(cfg, params, specs, mesh, jit_wrapper=aot_spy, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    # 1. warmup across TWO prefill buckets (16, 32) + B=(1, 2) + empty batch_sizes=()
    eng.warmup(batch_sizes=(1, 2), prefill_buckets=(16, 32), with_mtp=True, with_snapstore=True)
    eng.warmup(batch_sizes=(), prefill_buckets=(16,), with_mtp=False, with_snapstore=False)

    # 2. Repeated alloc_cache() reuses the SAME 3 alloc programs (alloc_kv, alloc_gdn, alloc_h_carry)
    c1, c2 = eng.alloc_cache(), eng.alloc_cache()
    try:
        assert {"alloc_kv", "alloc_gdn", "alloc_h_carry"}.issubset(registered.keys())
        assert "prefill_block_auto_t16" in registered and "prefill_block_auto_t32" in registered
        assert "spec_accept_replay_b1" in registered and "spec_accept_replay_b2" in registered

        # 3. Calling with BOTH scalar sampler AND vector [B] sampler + DIFFERENT stop_ids uses exact 1st signatures!
        z0 = eng.prefill_piece(c1, np.arange(16, dtype=np.int32), pos=0, valid_len=6)
        s_scalar = DeviceSampler(0.7, 0.9, 10, seed=5)
        t0 = eng.sample_first_token(z0, s_scalar)
        _ = eng.decode_rows([c1], [t0], [6], s_scalar)
        dr, ca, q_p = eng.mtp_start_rows([c1], [t0], [7], s_scalar)
        _, b1, dr, ca, q_p = eng.mtp_step_rows([c1], [t0], dr, ca, q_p, [7], s_scalar, stop_ids=(1,))
        s_vec = DeviceSampler([0.0], [1.0], [0], seed=6)
        _, _, _, _, _ = eng.mtp_step_rows([c1], b1, dr, ca, q_p, [8], s_vec, stop_ids=(2,))

        # 4. Host guards (duplicate cache, empty batch, OOB chunk_idx, OOB pos, bad draft shape pre-Phase 1)
        with pytest.raises(ValueError, match="non-empty"):
            eng.decode_rows([], [], [], s_scalar)
        with pytest.raises(ValueError, match="duplicate"):
            eng.decode_rows([c1, c1], [1, 2], [2, 2], s_scalar)
        with pytest.raises(ValueError, match="chunk_idx"):
            eng.snapshot_chunk(c1, 99)
        with pytest.raises(ValueError, match="chunk_idx"):
            eng.snapshot_chunk(c1, -1)
        with pytest.raises(ValueError, match="out of valid range"):
            eng.decode_rows([c1], [1], [0], s_scalar)  # pos=0 illegal when has_mtp=True
        with pytest.raises(ValueError, match="drafts shape"):
            eng.mtp_step_rows([c1], [1], jnp.zeros((1, 2), jnp.int32), ca, q_p, [8], s_scalar)
        # Verify c1 KV buffers were NOT donated/deleted by failed pre-Phase-1 validation!
        for leaf in jax.tree_util.tree_leaves(c1["kv"]):
            assert not leaf.is_deleted()
    finally:
        delete_cache(c1)
        delete_cache(c2)

    # 5. has_mtp=False complete execution path
    cfg_no_mtp = Cfg(**{**cfg.__dict__, "num_nextn_predict_layers": 0})
    p_nm, s_nm = init_random_params(cfg_no_mtp, seed=42, mesh=mesh, has_mtp=False)
    eng_nm = Qwen38Engine(cfg_no_mtp, p_nm, s_nm, mesh, n_cand_target=128, topk_chunk_size=128)
    assert not eng_nm.has_mtp
    c_nm = eng_nm.alloc_cache()
    try:
        assert c_nm["mtp_kv"] is None and c_nm["h_carry"] is None
        z_nm = eng_nm.prefill_piece(c_nm, np.arange(16, dtype=np.int32), pos=0, valid_len=4)
        samp_nm = DeviceSampler(0.0, 1.0, 0, seed=0)
        t_nm = eng_nm.sample_first_token(z_nm, samp_nm)
        # pos=0 is valid when has_mtp=False
        t_dec = eng_nm.decode_rows([c_nm], [t_nm], [0], samp_nm)
        assert t_dec.shape == (1,)
        sl = eng_nm.snapshot_chunk(c_nm, 0)
        assert len(sl) == cfg_no_mtp.num_superblocks
        eng_nm.restore_chunk(c_nm, sl, 0)
        delete_cache(sl)
        with pytest.raises(RuntimeError, match="MTP is disabled"):
            eng_nm.mtp_start(c_nm, t_nm, 4, samp_nm)
    finally:
        delete_cache(c_nm)
