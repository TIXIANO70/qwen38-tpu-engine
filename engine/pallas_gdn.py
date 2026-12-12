"""Parametrized Pallas/Mosaic TPU kernel for Gated DeltaNet recurrent core (T <= 8).

Pre-computed inputs (post-conv1d, post-silu, post-l2norm q/k, v, z, and scalar
exp_g/beta in 1D SMEM) are supplied by XLA so Pallas:
- Never emits any `hist` tensor (avoiding Mosaic 8-sublane BlockSpec violations).
- Uses strictly identical `exp_g`/`beta` and `rec_prec` ("f32" | "bf16") as
  `gdn_recurrent_xla` and `gdn_replay` (zero Phase B -> Phase D drift).
- Shares a single `k` transpose and `[k, q, 0...]` MXU pack per QK head across
  all `gqa_gdn` value heads in `grid = (B, H_qk_local)`.
- Computes exact rank-1 output correction `o_t = qS_old + (q_t . k_t) * delta_t`
  and fuses `gdn_rmsnorm_gated` (`w * norm(o) * silu(z)` without `+1.0`).
- Omits `ns_ref` completely when `hist=True` (zero state write-back DMA) and
  aliases `S_in -> S_out` in-place when `hist=False`.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_SUBLANE_PAD = 8


def _row(x: jax.Array, t: int) -> jax.Array:
    """Extract row t from a [8, W] fp32 tile as [1, W] via exact masked reduction."""
    sub = lax.broadcasted_iota(jnp.int32, x.shape, 0)
    return jnp.sum(jnp.where(sub == t, x, 0.0), axis=0, keepdims=True)


def _pack_kq_8(k_row: jax.Array, q_row: jax.Array) -> jax.Array:
    """Pack [1, D] k_row and q_row into rows 0 and 1 of an 8-sublane [8, D] MXU tile."""
    d = k_row.shape[1]
    sub = lax.broadcasted_iota(jnp.int32, (_SUBLANE_PAD, d), 0)
    out = jnp.zeros((_SUBLANE_PAD, d), jnp.float32)
    out = jnp.where(sub == 0, jnp.broadcast_to(k_row, (_SUBLANE_PAD, d)), out)
    out = jnp.where(sub == 1, jnp.broadcast_to(q_row, (_SUBLANE_PAD, d)), out)
    return out


def _colmat(row: jax.Array, n: int) -> jax.Array:
    """Broadcast [1, n] row into [n, n] where row i is constant row[0, i]."""
    return jnp.transpose(jnp.broadcast_to(row, (n, n)))


def _gdn_kernel(
    q_ref,
    k_ref,
    v_ref,
    z_ref,
    s_ref,
    onorm_ref,
    exp_g_ref,
    beta_ref,
    y_ref,
    *ns_refs,
    t_len: int,
    h_v_local: int,
    gqa_gdn: int,
    hd_gdn: int,
    eps: float,
    rec_prec: str,
    hist: bool,
) -> None:
    f32 = jnp.float32
    b_idx = pl.program_id(0)
    g_idx = pl.program_id(1)

    q_blk = q_ref[...].astype(f32)  # [8, hd_gdn]
    k_blk = k_ref[...].astype(f32)  # [8, hd_gdn]
    v_blk = v_ref[...].astype(f32)  # [8, gqa_gdn * hd_gdn]
    z_blk = z_ref[...].astype(f32)  # [8, gqa_gdn * hd_gdn]
    onorm = onorm_ref[...].astype(f32)  # [1, hd_gdn]

    states = [s_ref[j].astype(f32) for j in range(gqa_gdn)]
    w_grp = gqa_gdn * hd_gdn
    sub_y = lax.broadcasted_iota(jnp.int32, (_SUBLANE_PAD, w_grp), 0)
    y = jnp.zeros((_SUBLANE_PAD, w_grp), f32)

    for t in range(t_len):
        q_t = _row(q_blk, t)  # [1, hd_gdn]
        k_t = _row(k_blk, t)  # [1, hd_gdn]
        v_t_grp = _row(v_blk, t)  # [1, gqa_gdn * hd_gdn]
        z_t_grp = _row(z_blk, t)  # [1, gqa_gdn * hd_gdn]

        # Shared across all gqa_gdn value heads belonging to QK head g_idx
        kq_mat = _pack_kq_8(k_t, q_t)  # [8, hd_gdn]
        kmat = _colmat(k_t, hd_gdn)  # [hd_gdn, hd_gdn]
        qk_dot = jnp.sum(q_t * k_t, axis=1, keepdims=True)  # [1, 1]

        outs_j = []
        for j in range(gqa_gdn):
            flat_idx = (b_idx * t_len + t) * h_v_local + g_idx * gqa_gdn + j
            eg = exp_g_ref[flat_idx]
            bt = beta_ref[flat_idx]

            # 1. Selective decay (forget gate)
            s_h = states[j] * eg

            # 2. Fused MXU read: row 0 = k_t^T S_old, row 1 = q_t^T S_old
            if rec_prec == "bf16":
                prod = jnp.matmul(
                    kq_mat.astype(jnp.bfloat16),
                    s_h.astype(jnp.bfloat16),
                    preferred_element_type=f32,
                )
            else:
                prod = jnp.matmul(
                    kq_mat,
                    s_h,
                    preferred_element_type=f32,
                    precision=lax.Precision.HIGHEST,
                )
            k_s = _row(prod, 0)  # [1, hd_gdn]
            q_s_old = _row(prod, 1)  # [1, hd_gdn]

            # 3. Delta-rule rank-1 update in VPU
            lo = j * hd_gdn
            hi = (j + 1) * hd_gdn
            v_j = v_t_grp[:, lo:hi]
            delta = (v_j - k_s) * bt
            s_h = s_h + kmat * delta
            states[j] = s_h

            # 4. Exact rank-1 output correction: q_t^T (S_old + k_t delta^T)
            o_j = q_s_old + qk_dot * delta

            # 5. Fused gdn_rmsnorm_gated: w * norm(o) * silu(z) (NO +1.0)
            z_j = z_t_grp[:, lo:hi]
            o_j = o_j * lax.rsqrt(jnp.mean(o_j * o_j, axis=1, keepdims=True) + eps) * onorm
            o_j = o_j * (z_j * jax.nn.sigmoid(z_j))
            outs_j.append(o_j)

        row_grp = outs_j[0] if gqa_gdn == 1 else jnp.concatenate(outs_j, axis=1)
        y = jnp.where(sub_y == t, jnp.broadcast_to(row_grp, (_SUBLANE_PAD, w_grp)), y)

    y_ref[...] = y.astype(y_ref.dtype)
    if not hist:
        ns_ref = ns_refs[0]
        for j in range(gqa_gdn):
            ns_ref[j] = states[j]


@functools.partial(jax.jit, static_argnames=("eps", "rec_prec", "hist", "interpret"))
def pallas_gdn_core(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    z: jax.Array,
    state: jax.Array,
    gdn_norm: jax.Array,
    exp_g: jax.Array,
    beta: jax.Array,
    *,
    eps: float = 1e-6,
    rec_prec: str = "f32",
    hist: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run Gated DeltaNet recurrent core + gated RMSNorm in Pallas for T <= 8.

    Args:
        q: Post-silu, post-l2norm scaled queries, shape [B, T, H_qk_local, hd_gdn] (fp32).
        k: Post-silu, post-l2norm keys, shape [B, T, H_qk_local, hd_gdn] (fp32).
        v: Post-silu values, shape [B, T, H_v_local, hd_gdn] (fp32).
        z: Output-gate pre-activations, shape [B, T, H_v_local, hd_gdn].
        state: Recurrent state, shape [B, H_v_local, hd_gdn, hd_gdn] (fp32).
        gdn_norm: Gated RMSNorm weight, shape [hd_gdn] (fp32).
        exp_g: Pre-computed exp(g) decay scalars, shape [B, T, H_v_local] (fp32).
        beta: Pre-computed sigmoid(b) learning rates, shape [B, T, H_v_local] (fp32).
        eps: RMSNorm epsilon.
        rec_prec: "f32" or "bf16" (must match gdn_recurrent_xla and gdn_replay).
        hist: If True, omits state write-back (ns_ref) and returns input `state` unchanged.
        interpret: Run Pallas in CPU interpret mode.

    Returns:
        (y [B, T, H_v_local, hd_gdn] in z.dtype, new_state [B, H_v_local, hd_gdn, hd_gdn] fp32).
    """
    if rec_prec not in ("f32", "bf16"):
        raise ValueError(f"rec_prec must be 'f32' or 'bf16', got {rec_prec!r}")

    bsz, t_len, h_qk_local, hd_gdn = q.shape
    h_v_local = v.shape[2]
    if t_len <= 0 or t_len > _SUBLANE_PAD:
        raise ValueError(f"pallas_gdn_core supports 1 <= T <= {_SUBLANE_PAD}, got T={t_len}")
    if h_v_local % h_qk_local != 0:
        raise ValueError(f"h_v_local ({h_v_local}) must be divisible by h_qk_local ({h_qk_local})")
    if not interpret:
        assert hd_gdn % 128 == 0, f"TPU Mosaic requires hd_gdn % 128 == 0, got {hd_gdn}"

    gqa_gdn = h_v_local // h_qk_local
    pad_t = _SUBLANE_PAD - t_len
    f32 = jnp.float32

    # Prepare VMEM-aligned [B, H_qk_local, 8, ...] inputs
    q_in = jnp.swapaxes(q.astype(f32), 1, 2)  # [B, H_qk, T, hd]
    k_in = jnp.swapaxes(k.astype(f32), 1, 2)  # [B, H_qk, T, hd]
    v_in = jnp.swapaxes(v.astype(f32).reshape(bsz, t_len, h_qk_local, gqa_gdn * hd_gdn), 1, 2)
    z_in = jnp.swapaxes(z.astype(f32).reshape(bsz, t_len, h_qk_local, gqa_gdn * hd_gdn), 1, 2)
    if pad_t > 0:
        q_in = jnp.pad(q_in, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
        k_in = jnp.pad(k_in, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
        v_in = jnp.pad(v_in, ((0, 0), (0, 0), (0, pad_t), (0, 0)))
        z_in = jnp.pad(z_in, ((0, 0), (0, 0), (0, pad_t), (0, 0)))

    s_in = state.astype(f32).reshape(bsz, h_qk_local, gqa_gdn, hd_gdn, hd_gdn)
    onorm_in = gdn_norm.astype(f32).reshape(1, hd_gdn)
    exp_g_smem = exp_g.astype(f32).reshape(-1)
    beta_smem = beta.astype(f32).reshape(-1)

    def _bg_spec(*dims: int) -> pl.BlockSpec:
        return pl.BlockSpec((None, None) + dims, lambda b, g: (b, g) + (0,) * len(dims))

    in_specs = [
        _bg_spec(_SUBLANE_PAD, hd_gdn),
        _bg_spec(_SUBLANE_PAD, hd_gdn),
        _bg_spec(_SUBLANE_PAD, gqa_gdn * hd_gdn),
        _bg_spec(_SUBLANE_PAD, gqa_gdn * hd_gdn),
        _bg_spec(gqa_gdn, hd_gdn, hd_gdn),
        pl.BlockSpec((1, hd_gdn), lambda b, g: (0, 0)),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]

    y_shape = jax.ShapeDtypeStruct((bsz, h_qk_local, _SUBLANE_PAD, gqa_gdn * hd_gdn), z.dtype)
    y_spec = _bg_spec(_SUBLANE_PAD, gqa_gdn * hd_gdn)

    kern = functools.partial(
        _gdn_kernel,
        t_len=t_len,
        h_v_local=h_v_local,
        gqa_gdn=gqa_gdn,
        hd_gdn=hd_gdn,
        eps=eps,
        rec_prec=rec_prec,
        hist=hist,
    )

    if hist:
        y_pad = pl.pallas_call(
            kern,
            grid=(bsz, h_qk_local),
            out_shape=y_shape,
            in_specs=in_specs,
            out_specs=y_spec,
            interpret=interpret,
        )(q_in, k_in, v_in, z_in, s_in, onorm_in, exp_g_smem, beta_smem)
        new_state = state.astype(f32)
    else:
        s_shape = jax.ShapeDtypeStruct((bsz, h_qk_local, gqa_gdn, hd_gdn, hd_gdn), f32)
        s_spec = _bg_spec(gqa_gdn, hd_gdn, hd_gdn)
        y_pad, s_out = pl.pallas_call(
            kern,
            grid=(bsz, h_qk_local),
            out_shape=(y_shape, s_shape),
            in_specs=in_specs,
            out_specs=(y_spec, s_spec),
            input_output_aliases={4: 1},
            interpret=interpret,
        )(q_in, k_in, v_in, z_in, s_in, onorm_in, exp_g_smem, beta_smem)
        new_state = s_out.reshape(bsz, h_v_local, hd_gdn, hd_gdn)

    # Unpad [B, H_qk_local, 8, gqa_gdn * hd_gdn] -> [B, T, H_v_local, hd_gdn]
    y_out = jnp.swapaxes(y_pad[:, :, :t_len, :], 1, 2).reshape(bsz, t_len, h_v_local, hd_gdn)
    return y_out, new_state
