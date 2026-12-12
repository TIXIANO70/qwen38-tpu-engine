"""Phase 2 Full Gated Attention tests: while_loop online softmax, int8 32-bit KV, and edge cases."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from engine.config import Cfg
from engine.model import (
    full_attn_attend_row,
    init_kv_cache,
    pack_kv_int8,
    unpack_kv_int8,
    update_kv_cache,
)


def _dense_causal_attention(
    q: np.ndarray,
    k_all: np.ndarray,
    v_all: np.ndarray,
    pos: int,
    valid_len: int,
) -> np.ndarray:
    """Reference exact fp32 causal attention for Q[T, H_q, d_h] over K/V[S, H_kv, d_h]."""
    t_len, h_q, d_h = q.shape
    s_len, h_kv, _ = k_all.shape
    g_rep = h_q // h_kv
    k_rep = np.repeat(k_all, g_rep, axis=1)  # [S, H_q, d_h]
    v_rep = np.repeat(v_all, g_rep, axis=1)

    end_pos = pos + valid_len
    out = np.zeros((t_len, h_q, d_h), dtype=np.float32)
    scale = d_h**-0.5
    for t in range(t_len):
        q_pos = pos + t
        if q_pos >= end_pos:
            continue
        k_lim = min(q_pos + 1, end_pos, s_len)
        if k_lim <= 0:
            continue
        scores = np.einsum("hd,shd->hs", q[t].astype(np.float32), k_rep[:k_lim].astype(np.float32)) * scale
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        out[t] = np.einsum("hs,shd->hd", probs, v_rep[:k_lim].astype(np.float32))
    return out


def test_pack_unpack_kv_int8_all_signed_values_exact() -> None:
    """Verify 32-bit pack/unpack roundtrips every signed int8 value [-127..127] with zero bit errors."""
    vals = np.arange(-127, 128, dtype=np.float32)  # 255 values
    # Pad to 256 (H_kv=2, T=4, d_h=32 -> 256 elements)
    arr = np.concatenate([vals, np.array([0.0], dtype=np.float32)]).reshape(4, 2, 32)
    k = jnp.asarray(arr, dtype=jnp.float32)
    v = jnp.asarray(-arr, dtype=jnp.float32)

    kv_p, ks, vs = pack_kv_int8(k, v)
    assert kv_p.dtype == jnp.int32 and kv_p.shape == (2, 4, 16)
    assert ks.dtype == jnp.float32 and ks.shape == (2, 4)
    assert vs.dtype == jnp.float32 and vs.shape == (2, 4)

    k_u, v_u = unpack_kv_int8(kv_p, ks, vs, out_dtype=jnp.float32)
    assert k_u.shape == (2, 4, 32)
    # Every row max-abs is <= 127; relative quantization error <= 0.5 / 127 of row max
    np.testing.assert_allclose(np.asarray(k_u), np.swapaxes(arr, 0, 1), rtol=1e-2, atol=0.6)
    np.testing.assert_allclose(np.asarray(v_u), np.swapaxes(-arr, 0, 1), rtol=1e-2, atol=0.6)

    # Exact integer roundtrip when row max is exactly 127.0 (scale == 1.0)
    row = np.arange(-127, 128, dtype=np.float32)
    exact_arr = np.concatenate([row, np.array([127.0], dtype=np.float32)]).reshape(1, 1, 256)
    kv_e, ks_e, vs_e = pack_kv_int8(jnp.asarray(exact_arr), jnp.asarray(exact_arr[::-1]))
    k_e, v_e = unpack_kv_int8(kv_e, ks_e, vs_e, out_dtype=jnp.float32)
    np.testing.assert_array_equal(np.asarray(k_e[0, 0]), exact_arr[0, 0])
    np.testing.assert_array_equal(np.asarray(v_e[0, 0]), exact_arr[0, 0])


@pytest.mark.parametrize("kv_dtype", ["bf16", "int8"])
@pytest.mark.parametrize("h_kv_local", [1, 2])
def test_full_attn_while_loop_matches_dense_prefill_and_decode(kv_dtype: str, h_kv_local: int) -> None:
    cfg = Cfg(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        num_hidden_layers=4,
        full_attention_interval=4,
        max_position_embeddings=256,
        num_attention_heads=4 * h_kv_local,
        num_key_value_heads=h_kv_local,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_len=256,
        kv_block=16,
        snap_chunk=64,
        kv_dtype=kv_dtype,
    )
    loc = cfg.local(n_kv=1, n_rep=1)
    rng = np.random.default_rng(101 + h_kv_local)

    # Exercise q_block=128 chunking with T=150 (> 128) and multiple kv_blocks=16
    t_pre = 150
    q_pre = rng.standard_normal((t_pre, loc.h_q_local, loc.head_dim)).astype(np.float32)
    k_pre = rng.standard_normal((t_pre, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    v_pre = rng.standard_normal((t_pre, loc.h_kv_local, loc.head_dim)).astype(np.float32)

    cache = init_kv_cache(loc, dtype=jnp.float32)
    cache = update_kv_cache(cache, jnp.asarray(k_pre), jnp.asarray(v_pre), pos=0, valid_len=t_pre, kv_dtype=kv_dtype)
    if kv_dtype == "int8":
        # Scales must stay strictly 1D [H_kv_local * max_len] for donate_argnums compatibility
        assert cache["ks"].ndim == 1 and cache["ks"].shape == (loc.h_kv_local * loc.max_len,)
        assert cache["vs"].ndim == 1 and cache["vs"].shape == (loc.h_kv_local * loc.max_len,)

    out_pre = full_attn_attend_row(jnp.asarray(q_pre), cache, pos=0, valid_len=t_pre, loc=loc)
    ref_pre = _dense_causal_attention(q_pre, k_pre, v_pre, pos=0, valid_len=t_pre)
    tol = 2.5e-2 if kv_dtype == "int8" else 1e-4
    np.testing.assert_allclose(np.asarray(out_pre), ref_pre, rtol=tol, atol=tol)

    # Incremental single-token decode via dynamic_update_slice at pos=t_pre
    q_dec = rng.standard_normal((1, loc.h_q_local, loc.head_dim)).astype(np.float32)
    k_dec = rng.standard_normal((1, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    v_dec = rng.standard_normal((1, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    cache = update_kv_cache(
        cache, jnp.asarray(k_dec), jnp.asarray(v_dec), pos=t_pre, valid_len=1, kv_dtype=kv_dtype, use_dynamic_slice=True
    )
    out_dec = full_attn_attend_row(jnp.asarray(q_dec), cache, pos=t_pre, valid_len=1, loc=loc)
    ref_dec = _dense_causal_attention(
        q_dec, np.concatenate([k_pre, k_dec], axis=0), np.concatenate([v_pre, v_dec], axis=0), pos=t_pre, valid_len=1
    )
    np.testing.assert_allclose(np.asarray(out_dec), ref_dec, rtol=tol, atol=tol)


@pytest.mark.parametrize("kv_dtype", ["bf16", "int8"])
def test_full_attn_valid_len_zero_and_fully_masked_rows_no_nan(kv_dtype: str) -> None:
    cfg = Cfg(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        num_hidden_layers=4,
        full_attention_interval=4,
        max_position_embeddings=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_len=64,
        kv_block=16,
        snap_chunk=64,
        kv_dtype=kv_dtype,
    )
    loc = cfg.local(n_kv=1, n_rep=1)
    rng = np.random.default_rng(7)
    cache0 = init_kv_cache(loc, dtype=jnp.float32)

    # 1. valid_len == 0 at pos=0 and pos=32: 0 iterations, 0 NaNs, cache untouched
    q = jnp.asarray(rng.standard_normal((16, loc.h_q_local, loc.head_dim)).astype(np.float32))
    k = jnp.asarray(rng.standard_normal((16, loc.h_kv_local, loc.head_dim)).astype(np.float32))
    v = jnp.asarray(rng.standard_normal((16, loc.h_kv_local, loc.head_dim)).astype(np.float32))

    for pos in (0, 32):
        cache_after = update_kv_cache(cache0, k, v, pos=pos, valid_len=0, kv_dtype=kv_dtype)
        for key in cache0:
            np.testing.assert_array_equal(np.asarray(cache_after[key]), np.asarray(cache0[key]))
        out0 = full_attn_attend_row(q, cache_after, pos=pos, valid_len=0, loc=loc)
        assert jnp.all(jnp.isfinite(out0))
        np.testing.assert_array_equal(np.asarray(out0), 0.0)

    # 2. 100%-masked padding rows in a padded bucket (T=32, valid_len=11)
    q32 = rng.standard_normal((32, loc.h_q_local, loc.head_dim)).astype(np.float32)
    k32 = rng.standard_normal((32, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    v32 = rng.standard_normal((32, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    cache1 = update_kv_cache(cache0, jnp.asarray(k32), jnp.asarray(v32), pos=0, valid_len=11, kv_dtype=kv_dtype)
    out32 = full_attn_attend_row(jnp.asarray(q32), cache1, pos=0, valid_len=11, loc=loc)
    assert jnp.all(jnp.isfinite(out32))
    # Padding rows [11:] must be exact zeros (zero exp(0)=1 leakage)
    np.testing.assert_array_equal(np.asarray(out32[11:]), 0.0)
    ref32 = _dense_causal_attention(q32, k32[:11], v32[:11], pos=0, valid_len=11)
    tol = 2.5e-2 if kv_dtype == "int8" else 1e-4
    np.testing.assert_allclose(np.asarray(out32[:11]), ref32[:11], rtol=tol, atol=tol)


@pytest.mark.parametrize("kv_dtype", ["bf16", "int8"])
def test_prefill_boundary_pos_plus_t_gt_max_len_preserves_prior_tokens(kv_dtype: str) -> None:
    """When pos + T > max_len (pos=48, T=32, valid_len=16, max_len=64), OOB drops never touch [0..47]."""
    cfg = Cfg(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        num_hidden_layers=4,
        full_attention_interval=4,
        max_position_embeddings=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        max_len=64,
        kv_block=16,
        snap_chunk=64,
        kv_dtype=kv_dtype,
    )
    loc = cfg.local(n_kv=1, n_rep=1)
    rng = np.random.default_rng(99)
    cache = init_kv_cache(loc, dtype=jnp.float32)

    k1 = rng.standard_normal((48, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    v1 = rng.standard_normal((48, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    cache = update_kv_cache(cache, jnp.asarray(k1), jnp.asarray(v1), pos=0, valid_len=48, kv_dtype=kv_dtype)
    snapshot_before = {k: np.asarray(v).copy() for k, v in cache.items()}

    # Second chunk of bucket size T=32 at pos=48 with valid_len=16 -> slots [48..63] valid, [64..79] OOB dropped!
    k2 = rng.standard_normal((32, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    v2 = rng.standard_normal((32, loc.h_kv_local, loc.head_dim)).astype(np.float32)
    q2 = rng.standard_normal((32, loc.h_q_local, loc.head_dim)).astype(np.float32)
    cache = update_kv_cache(cache, jnp.asarray(k2), jnp.asarray(v2), pos=48, valid_len=16, kv_dtype=kv_dtype)

    if kv_dtype == "bf16":
        np.testing.assert_array_equal(np.asarray(cache["k"])[:, :48, :], snapshot_before["k"][:, :48, :])
        np.testing.assert_array_equal(np.asarray(cache["v"])[:, :48, :], snapshot_before["v"][:, :48, :])
    else:
        np.testing.assert_array_equal(np.asarray(cache["kv"])[:, :48, :], snapshot_before["kv"][:, :48, :])
        ks_before = snapshot_before["ks"].reshape(loc.h_kv_local, loc.max_len)
        ks_after = np.asarray(cache["ks"]).reshape(loc.h_kv_local, loc.max_len)
        np.testing.assert_array_equal(ks_after[:, :48], ks_before[:, :48])

    out2 = full_attn_attend_row(jnp.asarray(q2), cache, pos=48, valid_len=16, loc=loc)
    assert jnp.all(jnp.isfinite(out2))
    ref2 = _dense_causal_attention(
        q2, np.concatenate([k1, k2[:16]], axis=0), np.concatenate([v1, v2[:16]], axis=0), pos=48, valid_len=16
    )
    tol = 2.5e-2 if kv_dtype == "int8" else 1e-4
    np.testing.assert_allclose(np.asarray(out2[:16]), ref2[:16], rtol=tol, atol=tol)
    np.testing.assert_array_equal(np.asarray(out2[16:]), 0.0)
