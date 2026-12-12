"""Phase 2 GDN math tests: gdn_chunked vs gdn_recurrent_xla vs pallas_gdn(interpret=True) vs gdn_replay."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from engine.config import Cfg
from engine.model import (
    conv_replay,
    gdn_chunked,
    gdn_layer_forward,
    gdn_prepare,
    gdn_recurrent_xla,
    gdn_replay,
    gdn_rmsnorm_gated,
    init_gdn_state,
)
from engine.pallas_gdn import pallas_gdn_core
from engine.weights import init_random_params


def _sample_gdn_inputs(
    *,
    bsz: int = 1,
    t_len: int = 4,
    h_qk: int = 2,
    h_v: int = 6,
    hd: int = 8,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    q_raw = rng.standard_normal((bsz, t_len, h_qk, hd)).astype(np.float32)
    k_raw = rng.standard_normal((bsz, t_len, h_qk, hd)).astype(np.float32)
    q = q_raw / np.sqrt(np.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6) * (hd**-0.5)
    k = k_raw / np.sqrt(np.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)
    v = rng.standard_normal((bsz, t_len, h_v, hd)).astype(np.float32)
    z = rng.standard_normal((bsz, t_len, h_v, hd)).astype(np.float32)
    g = -np.abs(rng.standard_normal((bsz, t_len, h_v)).astype(np.float32)) * 0.3
    exp_g = np.exp(g).astype(np.float32)
    beta = (1.0 / (1.0 + np.exp(-rng.standard_normal((bsz, t_len, h_v)).astype(np.float32)))).astype(np.float32)
    s0 = rng.standard_normal((bsz, h_v, hd, hd)).astype(np.float32) * 0.25
    onorm = (1.0 + rng.standard_normal((hd,)).astype(np.float32) * 0.1).astype(np.float32)
    return (
        jnp.asarray(q),
        jnp.asarray(k),
        jnp.asarray(v),
        jnp.asarray(z),
        jnp.asarray(g),
        jnp.asarray(exp_g),
        jnp.asarray(beta),
        jnp.asarray(s0),
        jnp.asarray(onorm),
    )


@pytest.mark.parametrize("t_len", [1, 17, 64, 70, 128, 130])
def test_gdn_chunked_matches_recurrent_xla(t_len: int) -> None:
    q, k, v, _, g, exp_g, beta, s0, _ = _sample_gdn_inputs(bsz=1, t_len=t_len, h_qk=2, h_v=6, hd=8, seed=t_len)
    y_chunk, s_chunk = gdn_chunked(q[0], k[0], v[0], g[0], beta[0], s0[0], chunk_prec="highest")
    y_rec, s_rec = gdn_recurrent_xla(q[0], k[0], v[0], exp_g[0], beta[0], s0[0], rec_prec="f32", hist=False)

    assert y_chunk.shape == (t_len, 6, 8)
    assert s_chunk.shape == (6, 8, 8)
    np.testing.assert_allclose(np.asarray(y_chunk), np.asarray(y_rec), rtol=2e-4, atol=2e-4)
    np.testing.assert_allclose(np.asarray(s_chunk), np.asarray(s_rec), rtol=2e-4, atol=2e-4)


def test_gdn_padded_prefill_freezes_state_and_conv() -> None:
    cfg = Cfg(
        hidden_size=32,
        intermediate_size=64,
        vocab_size=128,
        num_hidden_layers=4,
        full_attention_interval=4,
        max_position_embeddings=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_len=256,
        kv_block=64,
        snap_chunk=64,
    )
    loc = cfg.local(n_kv=1, n_rep=1)
    params, _ = init_random_params(cfg, seed=5, has_mtp=False)
    p = jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float32), params["blocks"][0]["gdn"][0])
    s0 = init_gdn_state(loc, conv_dtype=jnp.float32)

    rng = np.random.default_rng(19)
    x_valid = jnp.asarray(rng.standard_normal((70, 32)).astype(np.float32))
    x_pad = jnp.concatenate([x_valid, jnp.asarray(rng.standard_normal((58, 32)).astype(np.float32))], axis=0)

    out_exact, st_exact, _ = gdn_layer_forward(x_valid, p, s0, valid_len=70, loc=loc, mode="chunked")
    out_padded, st_padded, _ = gdn_layer_forward(x_pad, p, s0, valid_len=70, loc=loc, mode="chunked")

    np.testing.assert_allclose(np.asarray(out_padded[:70]), np.asarray(out_exact), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(st_padded["rec"]), np.asarray(st_exact["rec"]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(st_padded["conv"]), np.asarray(st_exact["conv"]), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("bsz", "t_len", "hd", "rec_prec", "hist"),
    [
        (1, 1, 8, "f32", False),
        (3, 1, 16, "bf16", False),
        (1, 4, 8, "f32", True),
        (3, 4, 8, "bf16", True),
        (3, 4, 16, "f32", False),
        (1, 4, 16, "bf16", True),
        (1, 8, 8, "f32", False),
        (3, 8, 8, "bf16", False),
        (3, 8, 16, "f32", True),
        (1, 8, 16, "bf16", True),
    ],
)
def test_pallas_gdn_interpret_matches_xla(bsz: int, t_len: int, hd: int, rec_prec: str, hist: bool) -> None:
    q, k, v, z, _, exp_g, beta, s0, onorm = _sample_gdn_inputs(
        bsz=bsz, t_len=t_len, h_qk=2, h_v=6, hd=hd, seed=bsz * 100 + t_len * 10 + hd
    )
    z_in = z.astype(jnp.bfloat16) if rec_prec == "bf16" else z

    y_pal, s_pal = pallas_gdn_core(
        q, k, v, z_in, s0, onorm, exp_g, beta, eps=1e-6, rec_prec=rec_prec, hist=hist, interpret=True
    )
    core_xla, s_xla = gdn_recurrent_xla(q, k, v, exp_g, beta, s0, rec_prec=rec_prec, hist=hist)
    y_xla = gdn_rmsnorm_gated(core_xla, z_in, onorm, eps=1e-6).astype(z_in.dtype)

    assert y_pal.dtype == z_in.dtype
    assert y_pal.shape == (bsz, t_len, 6, hd)
    assert s_pal.shape == (bsz, 6, hd, hd)

    if hist:
        # hist=True must omit ns_ref and preserve input state bit-for-bit
        np.testing.assert_array_equal(np.asarray(s_pal), np.asarray(s0))
        np.testing.assert_array_equal(np.asarray(s_xla), np.asarray(s0))

    tol = 2e-2 if rec_prec == "bf16" else 1e-4
    np.testing.assert_allclose(np.asarray(y_pal.astype(jnp.float32)), np.asarray(y_xla.astype(jnp.float32)), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(s_pal), np.asarray(s_xla), rtol=tol, atol=tol)


def test_pallas_gdn_tpu_alignment_guard() -> None:
    q, k, v, z, _, exp_g, beta, s0, onorm = _sample_gdn_inputs(bsz=1, t_len=4, h_qk=2, h_v=6, hd=8)
    with pytest.raises(AssertionError, match="hd_gdn % 128 == 0"):
        pallas_gdn_core(q, k, v, z, s0, onorm, exp_g, beta, interpret=False)


@pytest.mark.parametrize("rec_prec", ["f32", "bf16"])
def test_gdn_replay_and_conv_replay_exact_for_all_n_keep(rec_prec: str) -> None:
    cfg = Cfg(
        hidden_size=32,
        intermediate_size=64,
        vocab_size=128,
        num_hidden_layers=4,
        full_attention_interval=4,
        max_position_embeddings=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=6,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_len=256,
        kv_block=64,
        snap_chunk=64,
        gdn_rec_prec=rec_prec,
        gdn_backend="pallas",
    )
    loc = cfg.local(n_kv=1, n_rep=1)
    params, _ = init_random_params(cfg, seed=77, has_mtp=False)
    p = jax.tree_util.tree_map(lambda a: jnp.asarray(a), params["blocks"][0]["gdn"][0])
    s0 = init_gdn_state(loc, conv_dtype=jnp.bfloat16)
    rng = np.random.default_rng(33)
    # Seed non-zero initial conv + rec states to exercise real rollback
    s0 = {
        "conv": jnp.asarray(rng.standard_normal(s0["conv"].shape).astype(np.float32), dtype=jnp.bfloat16),
        "rec": jnp.asarray(rng.standard_normal(s0["rec"].shape).astype(np.float32) * 0.2),
    }
    x4 = jnp.asarray(rng.standard_normal((4, 32)).astype(np.float32), dtype=jnp.bfloat16)

    # Verify pass with hist=True (Pallas interpret) keeps s0 unchanged and returns kin
    _, st_after_verify, kin = gdn_layer_forward(x4, p, s0, valid_len=4, loc=loc, mode="recurrent", hist=True, interpret=True)
    assert kin is not None
    np.testing.assert_array_equal(np.asarray(st_after_verify["rec"]), np.asarray(s0["rec"]))
    np.testing.assert_array_equal(np.asarray(st_after_verify["conv"]), np.asarray(s0["conv"]))

    for n_keep in range(5):
        s_replayed = gdn_replay(
            s0["rec"], kin["k"], kin["v"], kin["exp_g"], kin["beta"], n_keep=n_keep, rec_prec=rec_prec
        )
        conv_replayed = conv_replay(kin["conv_hist"], n_keep=n_keep, conv_k=loc.conv_k)

        if n_keep == 0:
            np.testing.assert_array_equal(np.asarray(s_replayed), np.asarray(s0["rec"]))
            np.testing.assert_array_equal(np.asarray(conv_replayed), np.asarray(s0["conv"]))
        else:
            # Compare against direct non-hist forward of the first n_keep tokens (both XLA & Pallas!)
            _, st_ref_pal, _ = gdn_layer_forward(
                x4[:n_keep], p, s0, valid_len=n_keep, loc=loc, mode="recurrent", hist=False, interpret=True
            )
            q_m, k_m, v_m, _, _, eg_m, bt_m, conv_m, _ = gdn_prepare(x4[:n_keep], p, s0["conv"], n_keep, loc)
            _, rec_ref_xla = gdn_recurrent_xla(q_m, k_m, v_m, eg_m, bt_m, s0["rec"], rec_prec=rec_prec, hist=False)

            np.testing.assert_allclose(np.asarray(s_replayed), np.asarray(rec_ref_xla), rtol=1e-6, atol=1e-6)
            tol = 5e-3 if rec_prec == "bf16" else 1e-4
            np.testing.assert_allclose(np.asarray(s_replayed), np.asarray(st_ref_pal["rec"]), rtol=tol, atol=tol)
            np.testing.assert_array_equal(np.asarray(conv_replayed), np.asarray(st_ref_pal["conv"]))
            np.testing.assert_array_equal(np.asarray(conv_replayed), np.asarray(conv_m))
