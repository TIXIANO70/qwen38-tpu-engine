"""Pure functional JAX forward pass for Qwen/Qwen3.8-27B (Qwen3_5ForConditionalGeneration).

All tensor geometries derive strictly from LocalCfg (zero hardcoded production dims).
Implements:
- Zero-centered RMSNorm (`rmsnorm_zero`) vs gated GDN RMSNorm (`gdn_rmsnorm_gated`, no +1.0, SiLU).
- NeoX half-split Partial RoPE in fp32 with explicit cast back to activation dtype.
- Gated DeltaNet (`gdn_prepare`, `gdn_chunked` WY-representation with (I + tril(A, -1)) solve,
  `gdn_recurrent_xla`, `gdn_replay`, and Pallas backend dispatch governed by unified `gdn_rec_prec`).
- Full Gated Attention with `jax.lax.while_loop` online softmax, causal Q-chunk pruning + `lax.scan`,
  strict 1D KV scale fast-path for `h_kv == 1` (TP=8), unique OOB `mode="drop"` writes, and exact
  32-bit packed `int8` KV cache.
- Homogeneous 4-layer super-block (`3x GDN + 1x Full`) for both single-sequence prefill (`[T, D]`)
  and batched decode/verify (`superblock_forward_rows`, `[B, T, D]`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from engine.config import LocalCfg
from engine.pallas_gdn import pallas_gdn_core
from engine.quant8 import linear

_ATTN_NEG_INF = -1e30
_GDN_CHUNK_SIZE = 64
_VALID_KV_DTYPES = frozenset({"bf16", "int8"})
_VALID_REC_PRECS = frozenset({"f32", "bf16"})
_VALID_CHUNK_PRECS = frozenset({"highest", "default"})
_VALID_GDN_MODES = frozenset({"auto", "chunked", "recurrent"})

ReduceFn = Callable[[jax.Array], jax.Array]


def identity_reduce(x: jax.Array) -> jax.Array:
    """No-op reduction for single-device (TP=1) calls."""
    return x


# ---------------------------------------------------------------------------
# Basic arithmetic, norms, and Partial RoPE
# ---------------------------------------------------------------------------


def dot_t(x: jax.Array, w_t: jax.Array) -> jax.Array:
    """Compute x @ w_t.T in float32 without negative lax.dot_general axes."""
    if x.dtype != w_t.dtype:
        w_t = w_t.astype(x.dtype)
    prec = lax.Precision.HIGHEST if x.dtype == jnp.float32 else lax.Precision.DEFAULT
    return lax.dot_general(
        x,
        w_t,
        (((x.ndim - 1,), (1,)), ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )


def rmsnorm_zero(x: jax.Array, w: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Qwen3.5/3.8 zero-centered RMSNorm: (1.0 + w) * norm(x) in fp32."""
    x32 = x.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return (x32 * inv_rms * (1.0 + w.astype(jnp.float32))).astype(x.dtype)


def gdn_rmsnorm_gated(x: jax.Array, z: jax.Array, w: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Qwen3.5/3.8 GDN gated RMSNorm: w * norm(x) * silu(z) in fp32 (NO +1.0)."""
    x32 = x.astype(jnp.float32)
    inv_rms = lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    out = (x32 * inv_rms * w.astype(jnp.float32)) * jax.nn.silu(z.astype(jnp.float32))
    return out.astype(x.dtype)


def apply_partial_rope(
    x: jax.Array,
    positions: jax.Array,
    rotary_dim: int,
    rope_theta: float = 10_000_000.0,
) -> jax.Array:
    """Apply NeoX half-split Partial RoPE in fp32 on [0:rotary_dim], returning x.dtype.

    Args:
        x: Tensor of shape [..., T, H, d_h].
        positions: Integer positions of shape [..., T] matching leading dims of x.
        rotary_dim: Even number of rotated channels (head_dim * partial_rotary_factor).
        rope_theta: Base frequency (1e7 for Qwen3.8-27B).
    """
    half = rotary_dim // 2
    inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, rotary_dim, 2, dtype=jnp.float32) / float(rotary_dim)))
    angles = positions.astype(jnp.float32)[..., None] * inv_freq  # [..., T, half]
    cos = jnp.cos(angles)[..., None, :]  # [..., T, 1, half]
    sin = jnp.sin(angles)[..., None, :]  # [..., T, 1, half]

    x_rot = x[..., :rotary_dim].astype(jnp.float32)
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    x_pass = x[..., rotary_dim:].astype(jnp.float32)
    return jnp.concatenate([y1, y2, x_pass], axis=-1).astype(x.dtype)


# ---------------------------------------------------------------------------
# KV Cache allocation, 32-bit int8 pack/unpack, and safe writes
# ---------------------------------------------------------------------------


def init_kv_cache(loc: LocalCfg, *, dtype: jnp.dtype = jnp.bfloat16) -> dict[str, jax.Array]:
    """Allocate an empty single-sequence local KV cache for one Full Attention layer."""
    if loc.kv_dtype == "int8":
        return {
            "kv": jnp.zeros((loc.h_kv_local, loc.max_len, loc.head_dim // 2), dtype=jnp.int32),
            "ks": jnp.zeros((loc.h_kv_local * loc.max_len,), dtype=jnp.float32),
            "vs": jnp.zeros((loc.h_kv_local * loc.max_len,), dtype=jnp.float32),
        }
    return {
        "k": jnp.zeros((loc.h_kv_local, loc.max_len, loc.head_dim), dtype=dtype),
        "v": jnp.zeros((loc.h_kv_local, loc.max_len, loc.head_dim), dtype=dtype),
    }


def init_gdn_state(loc: LocalCfg, *, conv_dtype: jnp.dtype = jnp.bfloat16) -> dict[str, jax.Array]:
    """Allocate an empty single-sequence local GDN state (conv + recurrent) for one layer."""
    return {
        "conv": jnp.zeros((loc.conv_k - 1, loc.c_qkv_local), dtype=conv_dtype),
        "rec": jnp.zeros((loc.h_v_local, loc.hd_gdn, loc.hd_gdn), dtype=jnp.float32),
    }


def init_superblock_caches(
    loc: LocalCfg, *, dtype: jnp.dtype = jnp.bfloat16
) -> tuple[dict[str, jax.Array], list[dict[str, jax.Array]]]:
    """Allocate empty local caches (1 Full KV + gdn_per_block GDN states) for one super-block."""
    kv = init_kv_cache(loc, dtype=dtype)
    gdns = [init_gdn_state(loc, conv_dtype=dtype) for _ in range(loc.gdn_per_block)]
    return kv, gdns


def pack_kv_int8(k: jax.Array, v: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Quantize and pack K, V [T, H_kv_local, d_h] into int32[H_kv_local, T, d_h // 2] + scales.

    Uses 32-bit masking (`& 0xFF`) and shifts strictly in int32 (never uint8 shifts).
    """
    t_len, h_kv, d_h = k.shape
    d_q = d_h // 4
    k_h = jnp.swapaxes(k, 0, 1).astype(jnp.float32)  # [H_kv, T, d_h]
    v_h = jnp.swapaxes(v, 0, 1).astype(jnp.float32)

    ks = jnp.maximum(jnp.max(jnp.abs(k_h), axis=-1), 1e-12) / 127.0  # fp32[H_kv, T]
    vs = jnp.maximum(jnp.max(jnp.abs(v_h), axis=-1), 1e-12) / 127.0

    kq = jnp.clip(jnp.rint(k_h / ks[..., None]), -127, 127).astype(jnp.int8)
    vq = jnp.clip(jnp.rint(v_h / vs[..., None]), -127, 127).astype(jnp.int8)

    def _pack4(q_i8: jax.Array) -> jax.Array:
        b = q_i8.reshape(h_kv, t_len, 4, d_q).astype(jnp.int32) & jnp.int32(0xFF)
        return (
            b[..., 0, :]
            | (b[..., 1, :] << jnp.int32(8))
            | (b[..., 2, :] << jnp.int32(16))
            | (b[..., 3, :] << jnp.int32(24))
        )

    kv_packed = jnp.concatenate([_pack4(kq), _pack4(vq)], axis=-1)
    return kv_packed, ks.astype(jnp.float32), vs.astype(jnp.float32)


def unpack_kv_int8(
    kv_blk: jax.Array,
    ks_blk: jax.Array,
    vs_blk: jax.Array,
    *,
    out_dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[jax.Array, jax.Array]:
    """Unpack int32[H_kv_local, blk, d_h // 2] + fp32[H_kv_local, blk] scales -> (K, V)."""
    d_q = kv_blk.shape[-1] // 2
    kw = kv_blk[..., :d_q]
    vw = kv_blk[..., d_q:]

    def _unpack4(w: jax.Array) -> jax.Array:
        parts = [((w << jnp.int32(24 - 8 * j)) >> jnp.int32(24)) for j in range(4)]
        return jnp.concatenate(parts, axis=-1).astype(jnp.float32)

    k_out = (_unpack4(kw) * ks_blk[..., None]).astype(out_dtype)
    v_out = (_unpack4(vw) * vs_blk[..., None]).astype(out_dtype)
    return k_out, v_out


def update_kv_cache(
    kv_cache: dict[str, jax.Array],
    k: jax.Array,
    v: jax.Array,
    pos: jax.Array | int,
    valid_len: jax.Array | int,
    kv_dtype: str,
    *,
    use_dynamic_slice: bool = False,
) -> dict[str, jax.Array]:
    """Write K, V [T, H_kv_local, d_h] into single-sequence KV cache safely.

    Layout invariants:
    - When `kv_dtype == "int8"` and `H_kv_local == 1` (TP=8), `ks` and `vs` stay strictly 1D
      (`{0:T(1024)}`) with zero 2D reshape (preventing 8x sublane padding and preserving in-place
      `donate_argnums`).
    - `use_dynamic_slice=False` (prefill / padded buckets): tokens >= valid_len receive strictly
      unique OOB slots `max_len + arange(T)` dropped via `mode="drop", unique_indices=True`.
    - `use_dynamic_slice=True` (decode T=1 / MTP verify T=4): caller guarantees all `T` tokens
      are valid (`valid_len == T`) and `pos + T <= max_len` (in-place HBM update without copying
      the full KV buffer).
    """
    if kv_dtype not in _VALID_KV_DTYPES:
        raise ValueError(f"kv_dtype must be one of {sorted(_VALID_KV_DTYPES)}, got {kv_dtype!r}")

    t_len, h_kv, _ = k.shape
    pos_i32 = jnp.asarray(pos, dtype=jnp.int32)
    valid_i32 = jnp.clip(jnp.asarray(valid_len, dtype=jnp.int32), jnp.int32(0), jnp.int32(t_len))

    if kv_dtype == "int8":
        max_len = kv_cache["kv"].shape[1]
        kv_p, ks, vs = pack_kv_int8(k, v)
        if use_dynamic_slice:
            kv_new = lax.dynamic_update_slice(kv_cache["kv"], kv_p, (0, pos_i32, 0))
            if h_kv == 1:
                ks_new = lax.dynamic_update_slice(kv_cache["ks"], ks[0], (pos_i32,))
                vs_new = lax.dynamic_update_slice(kv_cache["vs"], vs[0], (pos_i32,))
            else:
                ks_new = lax.dynamic_update_slice(kv_cache["ks"].reshape(h_kv, max_len), ks, (0, pos_i32)).reshape(-1)
                vs_new = lax.dynamic_update_slice(kv_cache["vs"].reshape(h_kv, max_len), vs, (0, pos_i32)).reshape(-1)
        else:
            offs = jnp.arange(t_len, dtype=jnp.int32)
            slots = jnp.where(offs < valid_i32, pos_i32 + offs, jnp.int32(max_len) + offs)
            kv_new = kv_cache["kv"].at[:, slots, :].set(kv_p, mode="drop", unique_indices=True)
            if h_kv == 1:
                ks_new = kv_cache["ks"].at[slots].set(ks[0], mode="drop", unique_indices=True)
                vs_new = kv_cache["vs"].at[slots].set(vs[0], mode="drop", unique_indices=True)
            else:
                ks_new = (
                    kv_cache["ks"].reshape(h_kv, max_len).at[:, slots].set(ks, mode="drop", unique_indices=True).reshape(-1)
                )
                vs_new = (
                    kv_cache["vs"].reshape(h_kv, max_len).at[:, slots].set(vs, mode="drop", unique_indices=True).reshape(-1)
                )
        return {"kv": kv_new, "ks": ks_new, "vs": vs_new}

    max_len = kv_cache["k"].shape[1]
    k_h = jnp.swapaxes(k, 0, 1).astype(kv_cache["k"].dtype)
    v_h = jnp.swapaxes(v, 0, 1).astype(kv_cache["v"].dtype)
    if use_dynamic_slice:
        k_new = lax.dynamic_update_slice(kv_cache["k"], k_h, (0, pos_i32, 0))
        v_new = lax.dynamic_update_slice(kv_cache["v"], v_h, (0, pos_i32, 0))
    else:
        offs = jnp.arange(t_len, dtype=jnp.int32)
        slots = jnp.where(offs < valid_i32, pos_i32 + offs, jnp.int32(max_len) + offs)
        k_new = kv_cache["k"].at[:, slots, :].set(k_h, mode="drop", unique_indices=True)
        v_new = kv_cache["v"].at[:, slots, :].set(v_h, mode="drop", unique_indices=True)
    return {"k": k_new, "v": v_new}


# ---------------------------------------------------------------------------
# Full Gated Attention (while_loop online softmax + causal Q-chunk pruning)
# ---------------------------------------------------------------------------


def full_attn_attend_row(
    q: jax.Array,
    kv_cache: dict[str, jax.Array],
    pos: jax.Array | int,
    valid_len: jax.Array | int,
    loc: LocalCfg,
) -> jax.Array:
    """Attend Q [T, H_q_local, d_h] against single-sequence KV cache via while_loop online softmax.

    Enforces:
    - Clamped `end_pos = min(pos + valid_len, max_len)` (prevents OOB `dynamic_slice` wrap).
    - Strict 1D scale slicing when `H_kv_local == 1` (`kv_dtype == "int8"`).
    - Causal per-Q-chunk pruning (`0` iterations on padding chunks and pruned future KV blocks).
    - `lax.scan` over Q-chunks when `T > 128 and T % 128 == 0` (avoids 8x HLO unroll at T=1024).
    - Zero NaNs even when `valid_len == 0` or on 100%-masked rows.

    Returns fp32[T, H_q_local, d_h].
    """
    t_len, h_q, d_h = q.shape
    h_kv = loc.h_kv_local
    g_rep = loc.q_per_kv_local
    kv_block = loc.kv_block
    scale = float(d_h) ** -0.5

    pos_i32 = jnp.asarray(pos, dtype=jnp.int32)
    valid_i32 = jnp.clip(jnp.asarray(valid_len, dtype=jnp.int32), jnp.int32(0), jnp.int32(t_len))
    end_pos = jnp.minimum(pos_i32 + valid_i32, jnp.int32(loc.max_len))

    # Group Q as [H_kv_local, q_per_kv_local, T, d_h]
    q_grp = jnp.swapaxes(q, 0, 1).reshape(h_kv, g_rep, t_len, d_h)
    q_prec = lax.Precision.HIGHEST if q.dtype == jnp.float32 else lax.Precision.DEFAULT

    if loc.kv_dtype == "int8" and h_kv > 1:
        ks_2d = kv_cache["ks"].reshape(h_kv, loc.max_len)
        vs_2d = kv_cache["vs"].reshape(h_kv, loc.max_len)
    else:
        ks_2d = vs_2d = None

    def _attend_q_chunk(q_c: jax.Array, q_start_i32: jax.Array) -> jax.Array:
        q_len = q_c.shape[2]
        q_pos = pos_i32 + q_start_i32 + jnp.arange(q_len, dtype=jnp.int32)
        chunk_end = jnp.minimum(pos_i32 + q_start_i32 + jnp.int32(q_len), end_pos)
        chunk_active = (valid_i32 > 0) & (pos_i32 + q_start_i32 < end_pos) & (chunk_end > 0)
        chunk_blocks = jnp.where(
            chunk_active,
            (chunk_end + jnp.int32(kv_block - 1)) // jnp.int32(kv_block),
            jnp.int32(0),
        )

        acc0 = jnp.zeros((h_kv, g_rep, q_len, d_h), dtype=jnp.float32)
        m0 = jnp.full((h_kv, g_rep, q_len), _ATTN_NEG_INF, dtype=jnp.float32)
        l0 = jnp.zeros((h_kv, g_rep, q_len), dtype=jnp.float32)

        def _body(state: tuple[jax.Array, jax.Array, jax.Array, jax.Array]):
            b, acc, m, l_acc = state
            k_start = b * jnp.int32(kv_block)
            if loc.kv_dtype == "int8":
                kv_blk = lax.dynamic_slice(kv_cache["kv"], (0, k_start, 0), (h_kv, kv_block, d_h // 2))
                if h_kv == 1:
                    ks_blk = lax.dynamic_slice(kv_cache["ks"], (k_start,), (kv_block,))[None, :]
                    vs_blk = lax.dynamic_slice(kv_cache["vs"], (k_start,), (kv_block,))[None, :]
                else:
                    assert ks_2d is not None and vs_2d is not None
                    ks_blk = lax.dynamic_slice(ks_2d, (0, k_start), (h_kv, kv_block))
                    vs_blk = lax.dynamic_slice(vs_2d, (0, k_start), (h_kv, kv_block))
                k_blk, v_blk = unpack_kv_int8(kv_blk, ks_blk, vs_blk, out_dtype=q.dtype)
            else:
                k_blk = lax.dynamic_slice(kv_cache["k"], (0, k_start, 0), (h_kv, kv_block, d_h)).astype(q.dtype)
                v_blk = lax.dynamic_slice(kv_cache["v"], (0, k_start, 0), (h_kv, kv_block, d_h)).astype(q.dtype)

            scores = (
                jnp.einsum("hgqd,hkd->hgqk", q_c, k_blk, preferred_element_type=jnp.float32, precision=q_prec)
                * scale
            )
            k_pos = k_start + jnp.arange(kv_block, dtype=jnp.int32)
            mask = (k_pos[None, :] <= q_pos[:, None]) & (k_pos[None, :] < end_pos) & (q_pos[:, None] < end_pos)
            mask_4d = mask[None, None, :, :]

            scores_masked = jnp.where(mask_4d, scores, _ATTN_NEG_INF)
            m_blk = jnp.max(scores_masked, axis=-1)
            m_new = jnp.maximum(m, m_blk)
            alpha = jnp.exp(m - m_new)
            p_blk = jnp.where(mask_4d, jnp.exp(scores_masked - m_new[..., None]), 0.0)
            l_new = l_acc * alpha + jnp.sum(p_blk, axis=-1)
            pv = jnp.einsum(
                "hgqk,hkd->hgqd",
                p_blk.astype(v_blk.dtype),
                v_blk,
                preferred_element_type=jnp.float32,
                precision=q_prec,
            )
            acc_new = acc * alpha[..., None] + pv
            return b + jnp.int32(1), acc_new, m_new, l_new

        _, acc_f, _, l_f = lax.while_loop(lambda st: st[0] < chunk_blocks, _body, (jnp.int32(0), acc0, m0, l0))
        return acc_f / jnp.maximum(l_f[..., None], 1e-12)

    q_block = min(128, t_len)
    if t_len == q_block:
        out_grp = _attend_q_chunk(q_grp, jnp.int32(0))
    elif t_len % q_block == 0:
        n_qblocks = t_len // q_block
        q_chunks = q_grp.reshape(h_kv, g_rep, n_qblocks, q_block, d_h)
        q_chunks = jnp.moveaxis(q_chunks, 2, 0)  # [n_qblocks, h_kv, g_rep, q_block, d_h]
        q_starts = jnp.arange(n_qblocks, dtype=jnp.int32) * jnp.int32(q_block)

        def _scan_body(_carry: None, item: tuple[jax.Array, jax.Array]):
            q_c, q_s = item
            return None, _attend_q_chunk(q_c, q_s)

        _, outs = lax.scan(_scan_body, None, (q_chunks, q_starts))
        out_grp = jnp.moveaxis(outs, 0, 2).reshape(h_kv, g_rep, t_len, d_h)
    else:
        out_chunks = [
            _attend_q_chunk(q_grp[:, :, qs : min(qs + q_block, t_len), :], jnp.int32(qs))
            for qs in range(0, t_len, q_block)
        ]
        out_grp = jnp.concatenate(out_chunks, axis=2)

    return jnp.swapaxes(out_grp.reshape(h_q, t_len, d_h), 0, 1)


def full_gated_attention(
    x_norm: jax.Array,
    p: dict[str, Any],
    kv_cache: dict[str, jax.Array],
    pos: jax.Array | int,
    valid_len: jax.Array | int,
    loc: LocalCfg,
    tp_reduce: ReduceFn = identity_reduce,
    *,
    rope_offset: int = 0,
    use_dynamic_slice: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Run one Full Gated Attention layer for a single sequence [T, D]."""
    t_len = x_norm.shape[0]
    qg = linear(x_norm, p["q_proj"]).reshape(t_len, loc.h_q_local, 2, loc.head_dim)
    q = rmsnorm_zero(qg[:, :, 0, :], p["q_norm"], loc.rms_norm_eps)
    gate = qg[:, :, 1, :]  # kept in activation dtype (bf16) until sigmoid
    k = rmsnorm_zero(
        linear(x_norm, p["k_proj"]).reshape(t_len, loc.h_kv_local, loc.head_dim), p["k_norm"], loc.rms_norm_eps
    )
    v = linear(x_norm, p["v_proj"]).reshape(t_len, loc.h_kv_local, loc.head_dim)

    pos_i32 = jnp.asarray(pos, dtype=jnp.int32)
    rope_positions = pos_i32 + jnp.int32(rope_offset) + jnp.arange(t_len, dtype=jnp.int32)
    q = apply_partial_rope(q, rope_positions, loc.rotary_dim, loc.rope_theta)
    k = apply_partial_rope(k, rope_positions, loc.rotary_dim, loc.rope_theta)

    kv_cache = update_kv_cache(kv_cache, k, v, pos_i32, valid_len, loc.kv_dtype, use_dynamic_slice=use_dynamic_slice)
    attn_out = full_attn_attend_row(q, kv_cache, pos_i32, valid_len, loc)
    gated = (attn_out * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(x_norm.dtype)
    out = linear(gated.reshape(t_len, loc.h_q_local * loc.head_dim), p["o_proj"])
    return tp_reduce(out), kv_cache


def full_gated_attention_rows(
    x_norm: jax.Array,
    p: dict[str, Any],
    kv_caches: list[dict[str, jax.Array]],
    positions: jax.Array,
    valid_lens: jax.Array,
    loc: LocalCfg,
    tp_reduce: ReduceFn = identity_reduce,
    *,
    rope_offset: int = 0,
    use_dynamic_slice: bool = True,
) -> tuple[jax.Array, list[dict[str, jax.Array]]]:
    """Batched [B, T, D] Full Gated Attention: 1 batched QKV/O GEMM + per-row KV update/while_loop."""
    bsz, t_len, _ = x_norm.shape
    if len(kv_caches) != bsz:
        raise ValueError(f"Expected {bsz} kv_caches, got {len(kv_caches)}")

    qg = linear(x_norm, p["q_proj"]).reshape(bsz, t_len, loc.h_q_local, 2, loc.head_dim)
    q = rmsnorm_zero(qg[:, :, :, 0, :], p["q_norm"], loc.rms_norm_eps)
    gate = qg[:, :, :, 1, :]
    k = rmsnorm_zero(
        linear(x_norm, p["k_proj"]).reshape(bsz, t_len, loc.h_kv_local, loc.head_dim), p["k_norm"], loc.rms_norm_eps
    )
    v = linear(x_norm, p["v_proj"]).reshape(bsz, t_len, loc.h_kv_local, loc.head_dim)

    pos_i32 = jnp.asarray(positions, dtype=jnp.int32)
    valid_i32 = jnp.asarray(valid_lens, dtype=jnp.int32)
    rope_positions = pos_i32[:, None] + jnp.int32(rope_offset) + jnp.arange(t_len, dtype=jnp.int32)[None, :]
    q = apply_partial_rope(q, rope_positions, loc.rotary_dim, loc.rope_theta)
    k = apply_partial_rope(k, rope_positions, loc.rotary_dim, loc.rope_theta)

    new_caches: list[dict[str, jax.Array]] = []
    attn_rows: list[jax.Array] = []
    for b in range(bsz):
        c_new = update_kv_cache(
            kv_caches[b], k[b], v[b], pos_i32[b], valid_i32[b], loc.kv_dtype, use_dynamic_slice=use_dynamic_slice
        )
        new_caches.append(c_new)
        attn_rows.append(full_attn_attend_row(q[b], c_new, pos_i32[b], valid_i32[b], loc))

    attn_out = jnp.stack(attn_rows, axis=0)  # fp32[B, T, H_q_local, d_h]
    gated = (attn_out * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(x_norm.dtype)
    out = linear(gated.reshape(bsz, t_len, loc.h_q_local * loc.head_dim), p["o_proj"])
    return tp_reduce(out), new_caches


# ---------------------------------------------------------------------------
# Gated DeltaNet (GDN): prepare, chunked WY, recurrent XLA, Pallas, replay
# ---------------------------------------------------------------------------


def _gdn_post_proj_single(
    qkv_raw: jax.Array,
    ba: jax.Array,
    p: dict[str, Any],
    conv_state: jax.Array,
    valid_len: jax.Array | int,
    loc: LocalCfg,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run causal conv1d (fp32), SiLU, L2 norm, and scalar gates for one sequence [T, ...]."""
    t_len = qkv_raw.shape[0]
    valid_i32 = jnp.clip(jnp.asarray(valid_len, dtype=jnp.int32), jnp.int32(0), jnp.int32(t_len))
    b_raw = ba[:, : loc.h_v_local]
    a_raw = ba[:, loc.h_v_local :]

    # Keep exact conv_state.dtype for state/history (preserves donate_argnums and valid_len=0 bit-exactness)
    conv_hist = jnp.concatenate([conv_state, qkv_raw.astype(conv_state.dtype)], axis=0)
    full_f32 = jnp.concatenate([conv_state.astype(jnp.float32), qkv_raw.astype(jnp.float32)], axis=0)
    conv_w = p["conv1d"].astype(jnp.float32)  # [K, C_qkv_local]
    qkv_conv = jnp.zeros((t_len, loc.c_qkv_local), dtype=jnp.float32)
    for tap in range(loc.conv_k):
        qkv_conv = qkv_conv + full_f32[tap : tap + t_len] * conv_w[tap]
    qkv_act = jax.nn.silu(qkv_conv)
    new_conv_state = lax.dynamic_slice(conv_hist, (valid_i32, 0), (loc.conv_k - 1, loc.c_qkv_local))

    q_dim = loc.h_qk_local * loc.hd_gdn
    q_raw = qkv_act[:, :q_dim].reshape(t_len, loc.h_qk_local, loc.hd_gdn)
    k_raw = qkv_act[:, q_dim : 2 * q_dim].reshape(t_len, loc.h_qk_local, loc.hd_gdn)
    v = qkv_act[:, 2 * q_dim :].reshape(t_len, loc.h_v_local, loc.hd_gdn)

    # L2 norm in fp32 (eps = 1e-6) + query head-dim scaling
    q = q_raw * lax.rsqrt(jnp.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6) * (float(loc.hd_gdn) ** -0.5)
    k = k_raw * lax.rsqrt(jnp.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6)

    g_raw = -jnp.exp(p["A_log"].astype(jnp.float32)) * jax.nn.softplus(a_raw + p["dt_bias"].astype(jnp.float32))
    beta_raw = jax.nn.sigmoid(b_raw)

    valid_mask = (jnp.arange(t_len, dtype=jnp.int32) < valid_i32)[:, None]
    g = jnp.where(valid_mask, g_raw, 0.0)
    exp_g = jnp.where(valid_mask, jnp.exp(g), 1.0)
    beta = jnp.where(valid_mask, beta_raw, 0.0)
    return q, k, v, g, exp_g, beta, new_conv_state, conv_hist


def gdn_prepare(
    x_norm: jax.Array,
    p: dict[str, Any],
    conv_state: jax.Array,
    valid_len: jax.Array | int,
    loc: LocalCfg,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Run GDN projections, causal conv1d (fp32), SiLU, L2 norm, and scalar gates in XLA.

    Padding positions `t >= valid_len` are frozen to `g=0.0, exp_g=1.0, beta=0.0`.
    `conv_hist` preserves `conv_state.dtype` identically for `conv_replay` + `donate_argnums`.
    """
    t_len = x_norm.shape[0]
    qkv_raw = linear(x_norm, p["in_proj_qkv"])
    z = linear(x_norm, p["in_proj_z"]).reshape(t_len, loc.h_v_local, loc.hd_gdn)
    ba = dot_t(x_norm, p["in_proj_ba"])
    q, k, v, g, exp_g, beta, new_conv_state, conv_hist = _gdn_post_proj_single(
        qkv_raw, ba, p, conv_state, valid_len, loc
    )
    return q, k, v, z, g, exp_g, beta, new_conv_state, conv_hist


def gdn_prepare_rows(
    x_norm: jax.Array,
    p: dict[str, Any],
    conv_states: list[jax.Array],
    valid_lens: jax.Array,
    loc: LocalCfg,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    list[jax.Array],
    list[jax.Array],
]:
    """Batched [B, T, D] GDN preparation: 1 batched QKV/Z/BA GEMM + per-row causal conv1d."""
    bsz, t_len, _ = x_norm.shape
    if len(conv_states) != bsz:
        raise ValueError(f"Expected {bsz} conv_states, got {len(conv_states)}")

    qkv_raw = linear(x_norm, p["in_proj_qkv"])  # [B, T, C_qkv_local]
    z = linear(x_norm, p["in_proj_z"]).reshape(bsz, t_len, loc.h_v_local, loc.hd_gdn)
    ba = dot_t(x_norm, p["in_proj_ba"])  # fp32[B, T, 2 * H_v_local]
    valid_i32 = jnp.asarray(valid_lens, dtype=jnp.int32)

    qs, ks, vs, gs, egs, bts, new_convs, conv_hists = [], [], [], [], [], [], [], []
    for b in range(bsz):
        qb, kb, vb, gb, egb, btb, ncb, chb = _gdn_post_proj_single(
            qkv_raw[b], ba[b], p, conv_states[b], valid_i32[b], loc
        )
        qs.append(qb)
        ks.append(kb)
        vs.append(vb)
        gs.append(gb)
        egs.append(egb)
        bts.append(btb)
        new_convs.append(ncb)
        conv_hists.append(chb)

    return (
        jnp.stack(qs, axis=0),
        jnp.stack(ks, axis=0),
        jnp.stack(vs, axis=0),
        z,
        jnp.stack(gs, axis=0),
        jnp.stack(egs, axis=0),
        jnp.stack(bts, axis=0),
        new_convs,
        conv_hists,
    )


def gdn_chunked(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    state: jax.Array,
    *,
    chunk_size: int = _GDN_CHUNK_SIZE,
    chunk_prec: str = "highest",
) -> tuple[jax.Array, jax.Array]:
    """Chunked WY-representation Gated DeltaNet for prefill (handles arbitrary T >= 1).

    Inverts `(I + tril(A, -1))` against `I [c, c]` (64 cols, 4x narrower than 2*hd RHS)
    and multiplies by `[v_beta | decayed_k_beta]` with `precision=prec`, honoring `chunk_prec`.
    """
    if chunk_prec not in _VALID_CHUNK_PRECS:
        raise ValueError(f"chunk_prec must be one of {sorted(_VALID_CHUNK_PRECS)}, got {chunk_prec!r}")
    t_len, h_qk, hd = q.shape
    if t_len <= 0:
        raise ValueError(f"gdn_chunked requires T >= 1, got T={t_len}")

    h_v = v.shape[1]
    gqa_gdn = h_v // h_qk
    prec = lax.Precision.HIGHEST if chunk_prec == "highest" else lax.Precision.DEFAULT

    # Grouped value attention: repeat_interleave (NEVER tile!)
    q_v = jnp.repeat(q, gqa_gdn, axis=1) if gqa_gdn > 1 else q
    k_v = jnp.repeat(k, gqa_gdn, axis=1) if gqa_gdn > 1 else k

    q_h = jnp.swapaxes(q_v.astype(jnp.float32), 0, 1)
    k_h = jnp.swapaxes(k_v.astype(jnp.float32), 0, 1)
    v_h = jnp.swapaxes(v.astype(jnp.float32), 0, 1)
    g_h = jnp.swapaxes(g.astype(jnp.float32), 0, 1)
    b_h = jnp.swapaxes(beta.astype(jnp.float32), 0, 1)

    pad_len = (chunk_size - (t_len % chunk_size)) % chunk_size
    if pad_len > 0:
        q_h = jnp.pad(q_h, ((0, 0), (0, pad_len), (0, 0)))
        k_h = jnp.pad(k_h, ((0, 0), (0, pad_len), (0, 0)))
        v_h = jnp.pad(v_h, ((0, 0), (0, pad_len), (0, 0)))
        g_h = jnp.pad(g_h, ((0, 0), (0, pad_len)))
        b_h = jnp.pad(b_h, ((0, 0), (0, pad_len)))

    n_chunks = (t_len + pad_len) // chunk_size
    v_beta = (v_h * b_h[..., None]).reshape(h_v, n_chunks, chunk_size, hd)
    k_beta = (k_h * b_h[..., None]).reshape(h_v, n_chunks, chunk_size, hd)
    q_c = q_h.reshape(h_v, n_chunks, chunk_size, hd)
    k_c = k_h.reshape(h_v, n_chunks, chunk_size, hd)
    g_c = g_h.reshape(h_v, n_chunks, chunk_size)

    cum_g = jnp.cumsum(g_c, axis=-1)
    idx = jnp.arange(chunk_size, dtype=jnp.int32)
    causal_mask = idx[:, None] >= idx[None, :]
    strict_lower_mask = idx[:, None] > idx[None, :]

    diff_g = cum_g[..., :, None] - cum_g[..., None, :]
    pairwise_decay = jnp.where(causal_mask, jnp.exp(jnp.minimum(jnp.where(causal_mask, diff_g, 0.0), 0.0)), 0.0)

    # Invert (I + tril(A, -1)) against [c, c] identity, then project U and W respecting chunk_prec
    eye_c = jnp.eye(chunk_size, dtype=jnp.float32)
    kk_beta = jnp.einsum("hcid,hcjd->hcij", k_beta, k_c, preferred_element_type=jnp.float32, precision=prec)
    ut_mat = eye_c + jnp.where(strict_lower_mask, kk_beta * pairwise_decay, 0.0)
    eye_batched = jnp.broadcast_to(eye_c, (h_v, n_chunks, chunk_size, chunk_size))
    m_inv = lax.linalg.triangular_solve(ut_mat, eye_batched, left_side=True, lower=True, unit_diagonal=True)

    decayed_k_beta = k_beta * jnp.exp(cum_g)[..., None]
    u_all = jnp.einsum("hcij,hcjd->hcid", m_inv, v_beta, preferred_element_type=jnp.float32, precision=prec)
    w_all = jnp.einsum("hcij,hcjd->hcid", m_inv, decayed_k_beta, preferred_element_type=jnp.float32, precision=prec)

    intra_attn = jnp.where(
        causal_mask,
        jnp.einsum("hcid,hcjd->hcij", q_c, k_c, preferred_element_type=jnp.float32, precision=prec) * pairwise_decay,
        0.0,
    )
    q_decayed = q_c * jnp.exp(cum_g)[..., None]
    k_decayed = k_c * jnp.exp(cum_g[..., -1:] - cum_g)[..., None]
    chunk_decay = jnp.exp(cum_g[..., -1])[..., None, None]

    xs = (
        jnp.swapaxes(u_all, 0, 1),
        jnp.swapaxes(w_all, 0, 1),
        jnp.swapaxes(q_decayed, 0, 1),
        jnp.swapaxes(k_decayed, 0, 1),
        jnp.swapaxes(intra_attn, 0, 1),
        jnp.swapaxes(chunk_decay, 0, 1),
    )

    def _chunk_step(s_carry: jax.Array, chunk_inputs: tuple[jax.Array, ...]):
        u_i, w_i, q_i, k_i, intra_i, decay_i = chunk_inputs
        ws = jnp.einsum("hcd,hdv->hcv", w_i, s_carry, preferred_element_type=jnp.float32, precision=prec)
        v_new = u_i - ws
        inter = jnp.einsum("hcd,hdv->hcv", q_i, s_carry, preferred_element_type=jnp.float32, precision=prec)
        intra = jnp.einsum("hcm,hmv->hcv", intra_i, v_new, preferred_element_type=jnp.float32, precision=prec)
        o_i = inter + intra
        s_next = s_carry * decay_i + jnp.einsum(
            "hck,hcv->hkv", k_i, v_new, preferred_element_type=jnp.float32, precision=prec
        )
        return s_next, o_i

    final_state, outs = lax.scan(_chunk_step, state.astype(jnp.float32), xs)
    out_full = jnp.swapaxes(outs, 0, 1).reshape(h_v, n_chunks * chunk_size, hd)[:, :t_len, :]
    return jnp.swapaxes(out_full, 0, 1), final_state


def _gdn_delta_update(
    s_decayed: jax.Array,
    k_t: jax.Array,
    v_t: jax.Array,
    k_s: jax.Array,
    beta_t: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Single source of truth for the rank-1 GDN delta-rule state update."""
    delta = (v_t.astype(jnp.float32) - k_s) * beta_t[..., None]
    s_new = s_decayed + k_t.astype(jnp.float32)[..., :, None] * delta[..., None, :]
    return s_new, delta


def gdn_state_step(
    state: jax.Array,
    k_t: jax.Array,
    v_t: jax.Array,
    exp_g_t: jax.Array,
    beta_t: jax.Array,
    *,
    rec_prec: str = "f32",
) -> tuple[jax.Array, jax.Array]:
    """Single recurrent delta-rule step shared by gdn_replay and scalar callers."""
    if rec_prec not in _VALID_REC_PRECS:
        raise ValueError(f"rec_prec must be one of {sorted(_VALID_REC_PRECS)}, got {rec_prec!r}")

    s_decayed = state.astype(jnp.float32) * exp_g_t[..., None, None]
    if rec_prec == "bf16":
        k_s = jnp.einsum(
            "...k,...kv->...v",
            k_t.astype(jnp.bfloat16),
            s_decayed.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
    else:
        k_s = jnp.einsum(
            "...k,...kv->...v",
            k_t.astype(jnp.float32),
            s_decayed,
            preferred_element_type=jnp.float32,
            precision=lax.Precision.HIGHEST,
        )
    return _gdn_delta_update(s_decayed, k_t, v_t, k_s, beta_t)


def gdn_recurrent_xla(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    exp_g: jax.Array,
    beta: jax.Array,
    state: jax.Array,
    *,
    rec_prec: str = "f32",
    hist: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Recurrent Gated DeltaNet in XLA for decode/verify (supports [T, ...] or [B, T, ...]).

    Stacks [k_t, q_t] into one contraction against s_decayed (single state read & bf16 cast)
    and shares `_gdn_delta_update` with `gdn_state_step` / `gdn_replay`.
    """
    if rec_prec not in _VALID_REC_PRECS:
        raise ValueError(f"rec_prec must be one of {sorted(_VALID_REC_PRECS)}, got {rec_prec!r}")

    unbatched = q.ndim == 3
    if unbatched:
        q = q[None]
        k = k[None]
        v = v[None]
        exp_g = exp_g[None]
        beta = beta[None]
        state = state[None]

    _, t_len, h_qk, _ = q.shape
    if t_len <= 0:
        raise ValueError(f"gdn_recurrent_xla requires T >= 1, got T={t_len}")

    h_v = v.shape[2]
    gqa_gdn = h_v // h_qk
    q_v = jnp.repeat(q, gqa_gdn, axis=2) if gqa_gdn > 1 else q
    k_v = jnp.repeat(k, gqa_gdn, axis=2) if gqa_gdn > 1 else k

    s_cur = state.astype(jnp.float32)
    outs = []
    for t in range(t_len):
        s_decayed = s_cur * exp_g[:, t, :, None, None]
        k_t = k_v[:, t]
        q_t = q_v[:, t]
        v_t = v[:, t]
        b_t = beta[:, t]

        kq_t = jnp.stack([k_t, q_t], axis=-2)  # [B, H_v, 2, hd]
        if rec_prec == "bf16":
            prod = jnp.einsum(
                "bhmk,bhkv->bhmv",
                kq_t.astype(jnp.bfloat16),
                s_decayed.astype(jnp.bfloat16),
                preferred_element_type=jnp.float32,
            )
        else:
            prod = jnp.einsum(
                "bhmk,bhkv->bhmv",
                kq_t.astype(jnp.float32),
                s_decayed,
                preferred_element_type=jnp.float32,
                precision=lax.Precision.HIGHEST,
            )
        k_s = prod[:, :, 0, :]
        q_s_old = prod[:, :, 1, :]

        s_cur, delta = _gdn_delta_update(s_decayed, k_t, v_t, k_s, b_t)
        qk_dot = jnp.sum(q_t.astype(jnp.float32) * k_t.astype(jnp.float32), axis=-1, keepdims=True)
        outs.append(q_s_old + qk_dot * delta)

    y = jnp.stack(outs, axis=1)  # fp32[B, T, H_v, hd]
    out_state = state.astype(jnp.float32) if hist else s_cur
    if unbatched:
        return y[0], out_state[0]
    return y, out_state


def gdn_replay(
    s0: jax.Array,
    k_hist: jax.Array,
    v_hist: jax.Array,
    exp_g_hist: jax.Array,
    beta_hist: jax.Array,
    n_keep: jax.Array | int,
    *,
    rec_prec: str = "f32",
) -> jax.Array:
    """Replay the first `n_keep` tokens of a verify window onto `s0` (MTP rollback Phase D)."""
    if rec_prec not in _VALID_REC_PRECS:
        raise ValueError(f"rec_prec must be one of {sorted(_VALID_REC_PRECS)}, got {rec_prec!r}")
    t_len, h_qk, _ = k_hist.shape
    h_v = v_hist.shape[1]
    gqa_gdn = h_v // h_qk
    k_v = jnp.repeat(k_hist, gqa_gdn, axis=1) if gqa_gdn > 1 else k_hist
    n_keep_i32 = jnp.clip(jnp.asarray(n_keep, dtype=jnp.int32), jnp.int32(0), jnp.int32(t_len))

    s = s0.astype(jnp.float32)
    for t in range(t_len):
        s_next, _ = gdn_state_step(
            s,
            k_v[t],
            v_hist[t],
            exp_g_hist[t],
            beta_hist[t],
            rec_prec=rec_prec,
        )
        s = jnp.where(jnp.int32(t) < n_keep_i32, s_next, s)
    return s


def conv_replay(conv_hist: jax.Array, n_keep: jax.Array | int, conv_k: int) -> jax.Array:
    """Extract exact conv_state [K - 1, C_qkv_local] after committing `n_keep` tokens."""
    max_shift = conv_hist.shape[0] - (conv_k - 1)
    shift = jnp.clip(jnp.asarray(n_keep, dtype=jnp.int32), jnp.int32(0), jnp.int32(max_shift))
    return lax.dynamic_slice(conv_hist, (shift, 0), (conv_k - 1, conv_hist.shape[-1]))


def gdn_layer_forward(
    x_norm: jax.Array,
    p: dict[str, Any],
    gdn_state: dict[str, jax.Array],
    valid_len: jax.Array | int,
    loc: LocalCfg,
    tp_reduce: ReduceFn = identity_reduce,
    *,
    mode: str = "auto",
    hist: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array], dict[str, jax.Array] | None]:
    """Run one Gated DeltaNet layer for a single sequence [T, D]."""
    if mode not in _VALID_GDN_MODES:
        raise ValueError(f"mode must be one of {sorted(_VALID_GDN_MODES)}, got {mode!r}")

    t_len = x_norm.shape[0]
    q, k, v, z, g, exp_g, beta, new_conv, conv_hist = gdn_prepare(
        x_norm, p, gdn_state["conv"], valid_len, loc
    )

    use_chunked = (mode == "chunked") or (mode == "auto" and t_len > 8)
    if use_chunked:
        if hist:
            raise ValueError("hist=True is only valid for recurrent decode/verify (T <= 8)")
        core_out, new_rec = gdn_chunked(
            q,
            k,
            v,
            g,
            beta,
            gdn_state["rec"],
            chunk_prec=loc.gdn_chunk_prec,
        )
        y = gdn_rmsnorm_gated(core_out, z, p["gdn_norm"], loc.rms_norm_eps)
    elif loc.gdn_backend == "pallas":
        y_b, new_rec_b = pallas_gdn_core(
            q[None],
            k[None],
            v[None],
            z[None],
            gdn_state["rec"][None],
            p["gdn_norm"],
            exp_g[None],
            beta[None],
            eps=loc.rms_norm_eps,
            rec_prec=loc.gdn_rec_prec,
            hist=hist,
            interpret=interpret,
        )
        y = y_b[0]
        new_rec = new_rec_b[0]
    else:
        core_out, new_rec = gdn_recurrent_xla(
            q,
            k,
            v,
            exp_g,
            beta,
            gdn_state["rec"],
            rec_prec=loc.gdn_rec_prec,
            hist=hist,
        )
        y = gdn_rmsnorm_gated(core_out, z, p["gdn_norm"], loc.rms_norm_eps)

    out = linear(y.reshape(t_len, loc.h_v_local * loc.hd_gdn).astype(x_norm.dtype), p["out_proj"])
    out = tp_reduce(out)

    if hist:
        kin = {
            "k": k,
            "v": v,
            "exp_g": exp_g,
            "beta": beta,
            "conv_hist": conv_hist,
        }
        return out, gdn_state, kin

    return out, {"conv": new_conv, "rec": new_rec}, None


def gdn_layer_forward_rows(
    x_norm: jax.Array,
    p: dict[str, Any],
    gdn_states: list[dict[str, jax.Array]],
    valid_lens: jax.Array,
    loc: LocalCfg,
    tp_reduce: ReduceFn = identity_reduce,
    *,
    hist: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, list[dict[str, jax.Array]], list[dict[str, jax.Array]] | None]:
    """Batched [B, T, D] GDN layer (T <= 8): 1 batched GEMM + batched Pallas/XLA recurrent core."""
    bsz, t_len, _ = x_norm.shape
    if len(gdn_states) != bsz:
        raise ValueError(f"Expected {bsz} gdn_states, got {len(gdn_states)}")
    if t_len <= 0 or t_len > 8:
        raise ValueError(f"gdn_layer_forward_rows supports 1 <= T <= 8, got T={t_len}")

    conv_list = [st["conv"] for st in gdn_states]
    rec_batch = gdn_states[0]["rec"][None] if bsz == 1 else jnp.stack([st["rec"] for st in gdn_states], axis=0)
    q, k, v, z, _, exp_g, beta, new_convs, conv_hists = gdn_prepare_rows(x_norm, p, conv_list, valid_lens, loc)

    if loc.gdn_backend == "pallas":
        y, new_rec_batch = pallas_gdn_core(
            q,
            k,
            v,
            z,
            rec_batch,
            p["gdn_norm"],
            exp_g,
            beta,
            eps=loc.rms_norm_eps,
            rec_prec=loc.gdn_rec_prec,
            hist=hist,
            interpret=interpret,
        )
    else:
        core_out, new_rec_batch = gdn_recurrent_xla(
            q,
            k,
            v,
            exp_g,
            beta,
            rec_batch,
            rec_prec=loc.gdn_rec_prec,
            hist=hist,
        )
        y = gdn_rmsnorm_gated(core_out, z, p["gdn_norm"], loc.rms_norm_eps)

    out = linear(y.reshape(bsz, t_len, loc.h_v_local * loc.hd_gdn).astype(x_norm.dtype), p["out_proj"])
    out = tp_reduce(out)

    if hist:
        kins = [
            {
                "k": k[b],
                "v": v[b],
                "exp_g": exp_g[b],
                "beta": beta[b],
                "conv_hist": conv_hists[b],
            }
            for b in range(bsz)
        ]
        return out, gdn_states, kins

    new_states = [{"conv": new_convs[b], "rec": new_rec_batch[b]} for b in range(bsz)]
    return out, new_states, None


# ---------------------------------------------------------------------------
# MLP SwiGLU, Decoder Layers, Super-Blocks (single + batched rows), Backbone
# ---------------------------------------------------------------------------


def mlp_swiglu(
    x: jax.Array,
    p: dict[str, Any],
    tp_reduce: ReduceFn = identity_reduce,
) -> jax.Array:
    """SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x)) with TP sum reduction."""
    gate = linear(x, p["gate_proj"]).astype(jnp.float32)
    up = linear(x, p["up_proj"]).astype(jnp.float32)
    hidden = (jax.nn.silu(gate) * up).astype(x.dtype)
    return tp_reduce(linear(hidden, p["down_proj"]))


def gdn_decoder_layer(
    x: jax.Array,
    p: dict[str, Any],
    gdn_state: dict[str, jax.Array],
    valid_len: jax.Array | int,
    loc: LocalCfg,
    tp_reduce: ReduceFn = identity_reduce,
    *,
    mode: str = "auto",
    hist: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array], dict[str, jax.Array] | None]:
    """One GDN transformer decoder layer: ln1 -> GDN -> residual -> ln2 -> MLP -> residual."""
    h, new_state, kin = gdn_layer_forward(
        rmsnorm_zero(x, p["ln1"], loc.rms_norm_eps),
        p,
        gdn_state,
        valid_len,
        loc,
        tp_reduce,
        mode=mode,
        hist=hist,
        interpret=interpret,
    )
    x = x + h
    x = x + mlp_swiglu(rmsnorm_zero(x, p["ln2"], loc.rms_norm_eps), p, tp_reduce)
    return x, new_state, kin


def full_decoder_layer(
    x: jax.Array,
    p: dict[str, Any],
    kv_cache: dict[str, jax.Array],
    pos: jax.Array | int,
    valid_len: jax.Array | int,
    loc: LocalCfg,
    tp_reduce: ReduceFn = identity_reduce,
    *,
    rope_offset: int = 0,
    use_dynamic_slice: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """One Full Gated Attention decoder layer: ln1 -> Full Attn -> residual -> ln2 -> MLP -> residual."""
    h, new_kv = full_gated_attention(
        rmsnorm_zero(x, p["ln1"], loc.rms_norm_eps),
        p,
        kv_cache,
        pos,
        valid_len,
        loc,
        tp_reduce,
        rope_offset=rope_offset,
        use_dynamic_slice=use_dynamic_slice,
    )
    x = x + h
    x = x + mlp_swiglu(rmsnorm_zero(x, p["ln2"], loc.rms_norm_eps), p, tp_reduce)
    return x, new_kv


def superblock_forward(
    x: jax.Array,
    block_params: dict[str, Any],
    kv_cache: dict[str, jax.Array],
    gdn_states: list[dict[str, jax.Array]],
    pos: jax.Array | int,
    valid_len: jax.Array | int,
    loc: LocalCfg,
    tp_reduce: ReduceFn = identity_reduce,
    *,
    mode: str = "auto",
    hist: bool = False,
    use_dynamic_slice: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, dict[str, jax.Array], list[dict[str, jax.Array]], list[dict[str, jax.Array]] | None]:
    """Execute one homogeneous super-block (`gdn_per_block` GDN layers + 1 Full Attention layer)."""
    new_gdn_states: list[dict[str, jax.Array]] = []
    kins: list[dict[str, jax.Array]] | None = [] if hist else None

    for g_params, g_state in zip(block_params["gdn"], gdn_states, strict=True):
        x, new_s, kin = gdn_decoder_layer(
            x,
            g_params,
            g_state,
            valid_len,
            loc,
            tp_reduce,
            mode=mode,
            hist=hist,
            interpret=interpret,
        )
        new_gdn_states.append(new_s)
        if kins is not None:
            assert kin is not None
            kins.append(kin)

    x, new_kv = full_decoder_layer(
        x,
        block_params["full"],
        kv_cache,
        pos,
        valid_len,
        loc,
        tp_reduce,
        use_dynamic_slice=use_dynamic_slice,
    )
    return x, new_kv, new_gdn_states, kins


def superblock_forward_rows(
    x: jax.Array,
    block_params: dict[str, Any],
    kv_caches: list[dict[str, jax.Array]],
    gdn_states_per_layer: list[list[dict[str, jax.Array]]],
    positions: jax.Array,
    valid_lens: jax.Array,
    loc: LocalCfg,
    tp_reduce: ReduceFn = identity_reduce,
    *,
    hist: bool = False,
    use_dynamic_slice: bool = True,
    interpret: bool = False,
) -> tuple[
    jax.Array,
    list[dict[str, jax.Array]],
    list[list[dict[str, jax.Array]]],
    list[list[dict[str, jax.Array]]] | None,
]:
    """Batched [B, T, D] super-block for decode_rows (T=1) and verify_block_rows (T=4).

    Args:
        x: [B, T, D] hidden states.
        kv_caches: list of B independent Full Attention KV caches (donated in AOT verify/decode).
        gdn_states_per_layer: [gdn_per_block][B] independent GDN state dicts (NOT donated when hist=True).
        positions: int32[B] sequence positions.
        valid_lens: int32[B] valid token counts per row in [0, T].

    Returns:
        (x_out [B, T, D], new_kv_caches [B], new_gdn_states_per_layer [gdn_per_block][B],
         kins_per_layer [gdn_per_block][B] if hist else None).
    """
    new_gdn_per_layer: list[list[dict[str, jax.Array]]] = []
    kins_per_layer: list[list[dict[str, jax.Array]]] | None = [] if hist else None

    for g_params, g_row_states in zip(block_params["gdn"], gdn_states_per_layer, strict=True):
        h, new_rows, kin_rows = gdn_layer_forward_rows(
            rmsnorm_zero(x, g_params["ln1"], loc.rms_norm_eps),
            g_params,
            g_row_states,
            valid_lens,
            loc,
            tp_reduce,
            hist=hist,
            interpret=interpret,
        )
        x = x + h
        x = x + mlp_swiglu(rmsnorm_zero(x, g_params["ln2"], loc.rms_norm_eps), g_params, tp_reduce)
        new_gdn_per_layer.append(new_rows)
        if kins_per_layer is not None:
            assert kin_rows is not None
            kins_per_layer.append(kin_rows)

    full_p = block_params["full"]
    h_attn, new_kvs = full_gated_attention_rows(
        rmsnorm_zero(x, full_p["ln1"], loc.rms_norm_eps),
        full_p,
        kv_caches,
        positions,
        valid_lens,
        loc,
        tp_reduce,
        use_dynamic_slice=use_dynamic_slice,
    )
    x = x + h_attn
    x = x + mlp_swiglu(rmsnorm_zero(x, full_p["ln2"], loc.rms_norm_eps), full_p, tp_reduce)
    return x, new_kvs, new_gdn_per_layer, kins_per_layer


def forward_backbone_single_device(
    tokens: jax.Array,
    params: dict[str, Any],
    kv_caches: list[dict[str, jax.Array]],
    gdn_states: list[list[dict[str, jax.Array]]],
    pos: jax.Array | int,
    valid_len: jax.Array | int,
    loc: LocalCfg,
    *,
    mode: str = "auto",
    use_dynamic_slice: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, list[dict[str, jax.Array]], list[list[dict[str, jax.Array]]]]:
    """Single-device (TP=1) full backbone forward returning (logits_fp32, h_norm, kv_caches, gdn_states)."""
    x = jnp.take(params["embed"], tokens, axis=0)
    new_kvs: list[dict[str, jax.Array]] = []
    new_gdns: list[list[dict[str, jax.Array]]] = []
    for block_p, kv_c, g_states in zip(params["blocks"], kv_caches, gdn_states, strict=True):
        x, n_kv, n_g, _ = superblock_forward(
            x,
            block_p,
            kv_c,
            g_states,
            pos,
            valid_len,
            loc,
            identity_reduce,
            mode=mode,
            hist=False,
            use_dynamic_slice=use_dynamic_slice,
            interpret=interpret,
        )
        new_kvs.append(n_kv)
        new_gdns.append(n_g)

    h_norm = rmsnorm_zero(x, params["norm"], loc.rms_norm_eps)
    logits = dot_t(h_norm, params["lm_head"])  # fp32[T, V]
    return logits, h_norm, new_kvs, new_gdns
