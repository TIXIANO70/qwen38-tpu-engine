"""2D ("kv", "rep") sharded execution engine, on-chip DeviceSampler, and 3-phase MTP orchestrator.

Key invariants:
- 2D mesh `Mesh(create_device_mesh((4, 2)), ("kv", "rep"))` with `jax.shard_map(..., check_vma=False)`.
- 1 compiled program per homogeneous 4-layer super-block (`3x GDN + 1x Full`) invoked `num_superblocks`
  times in Python (NO `lax.scan` 3D weight stacking).
- On-chip `DeviceSampler` used for ALL tokens (including token #1 after prefill): exact `chunked_top_k`,
  dynamic `top_k` before softmax/top-p (32-step bisection + provably exact `min(vals >= lo)` snapping),
  24-step `top_p` bisection, and `keep = keep_k & ((p >= thr_p) | is_argmax)`.
- 3-phase AOT MTP (`k=3`):
  1. `num_superblocks x verify_block_rows` (`kv_caches` donated, `gdn_states` NOT donated).
  2. `1 x spec_accept_and_replay` (6-way PRNG split, 512 KB x B `spec_accept`, donates all 48 GDN states).
  3. `1 x mtp_propose_rows` (donates `mtp_kv`, fuses Phase E + d=0..2, updates `h_carry[b] = h_backbone[b, a[b]]`).
- 2 SnapStore XLA programs (`snapshot_chunk` non-donating, `restore_chunk` donating) across all KV layers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from engine.config import Cfg, LocalCfg
from engine.model import (
    dot_t,
    rmsnorm_zero,
    superblock_forward,
    superblock_forward_rows,
)
from engine.mtp import (
    all_gather_tp,
    chip_rank,
    embed_lookup,
    mtp_prefill_chunk,
    mtp_propose_rows_local,
    mtp_start_rows_local,
    mtp_sync_step_rows,
    spec_accept_and_replay_local,
    tp_psum,
    tp_size_local,
)
from engine.weights import param_specs

_R = P()
_TP_AXIS = ("kv", "rep")
MAX_STOP_IDS = 16

JitWrapper = Callable[[Callable[..., Any], str, tuple[int, ...]], Callable[..., Any]]


def _default_jit(fn: Callable[..., Any], _name: str, donate_argnums: tuple[int, ...] = ()) -> Callable[..., Any]:
    return jax.jit(fn, donate_argnums=donate_argnums)


def pack_stop_ids(stop_ids: Sequence[int] | np.ndarray | jax.Array) -> np.ndarray:
    """Pack up to MAX_STOP_IDS stop token IDs into a fixed int32[MAX_STOP_IDS] array padded with -1."""
    arr = np.asarray(stop_ids, dtype=np.int32).reshape(-1)
    if arr.size > MAX_STOP_IDS:
        raise ValueError(f"At most {MAX_STOP_IDS} stop_ids supported for AOT single-program execution, got {arr.size}")
    out = np.full((MAX_STOP_IDS,), -1, dtype=np.int32)
    if arr.size > 0:
        out[: arr.size] = arr
    return out


def _validate_batch_caches(caches_list: list[dict[str, Any]]) -> int:
    """Validate non-empty batch with unique cache handles (required for donate_argnums safety)."""
    bsz = len(caches_list)
    if bsz <= 0:
        raise ValueError("caches_list must be non-empty")
    if len({id(c) for c in caches_list}) != bsz:
        raise ValueError("caches_list contains duplicate cache handles (unsafe for donate_argnums)")
    return bsz


# ---------------------------------------------------------------------------
# 2D Mesh & Cache PyTree specs / on-device allocation
# ---------------------------------------------------------------------------


def make_mesh(
    devices: Sequence[Any] | None = None,
    shape: tuple[int, int] | None = None,
) -> Mesh:
    """Create the canonical 2D ('kv', 'rep') mesh ((4, 2) for 8 chips, (1, 1) for 1 device)."""
    devs = list(jax.devices() if devices is None else devices)
    if shape is None:
        if len(devs) == 8:
            shape = (4, 2)
        elif len(devs) == 1:
            shape = (1, 1)
        else:
            raise ValueError(
                f"Cannot infer ('kv', 'rep') mesh shape for {len(devs)} devices; pass explicit shape=(n_kv, n_rep)"
            )
    if shape[0] * shape[1] != len(devs):
        devs = devs[: shape[0] * shape[1]]
        if len(devs) != shape[0] * shape[1]:
            raise ValueError(f"Requested mesh shape {shape} requires {shape[0] * shape[1]} devices, found {len(devs)}")
    return Mesh(mesh_utils.create_device_mesh(shape, devices=devs), _TP_AXIS)


def kv_layer_spec(cfg: Cfg) -> dict[str, P]:
    """PartitionSpec for one Full Attention layer's KV cache (backbone or MTP)."""
    if cfg.kv_dtype == "int8":
        return {"kv": P("kv", None, None), "ks": P("kv"), "vs": P("kv")}
    return {"k": P("kv", None, None), "v": P("kv", None, None)}


def gdn_layer_spec() -> dict[str, P]:
    """PartitionSpec for one Gated DeltaNet layer's state (conv + recurrent)."""
    return {"conv": P(None, _TP_AXIS), "rec": P(_TP_AXIS, None, None)}


def kin_layer_spec() -> dict[str, P]:
    """PartitionSpec for one Gated DeltaNet layer's speculative verify history (kin)."""
    return {
        "k": P(None, _TP_AXIS, None),
        "v": P(None, _TP_AXIS, None),
        "exp_g": P(None, _TP_AXIS),
        "beta": P(None, _TP_AXIS),
        "conv_hist": P(None, _TP_AXIS),
    }


def cache_specs(cfg: Cfg, *, has_mtp: bool | None = None) -> dict[str, Any]:
    """Return canonical PartitionSpecs for a single sequence's complete cache PyTree."""
    if has_mtp is None:
        has_mtp = cfg.num_nextn_predict_layers > 0
    kv_sp = kv_layer_spec(cfg)
    gdn_sp = gdn_layer_spec()
    return {
        "kv": [kv_sp for _ in range(cfg.num_superblocks)],
        "gdn": [[gdn_sp for _ in range(cfg.gdn_per_block)] for _ in range(cfg.num_superblocks)],
        "mtp_kv": kv_sp if has_mtp else None,
        "h_carry": _R if has_mtp else None,
    }


def _make_alloc_programs(
    cfg: Cfg,
    loc: LocalCfg,
    mesh: Mesh,
    dtype: jnp.dtype,
    jit_fn: JitWrapper,
) -> tuple[Callable[[], dict[str, jax.Array]], Callable[[], dict[str, jax.Array]], Callable[[], jax.Array]]:
    """Build 3 reusable shard_map cache allocation programs (alloc_kv, alloc_gdn, alloc_h_carry)."""
    kv_sp = kv_layer_spec(cfg)
    gdn_sp = gdn_layer_spec()
    # Replicated scalar anchor carries `mesh` (N devices) through jax.export / Exported.call
    # so 0-input shard_map allocations lower for `mesh.size` devices instead of 1 device.
    anchor = jax.device_put(np.int32(0), NamedSharding(mesh, _R))

    def _kv_local(_anchor: jax.Array) -> dict[str, jax.Array]:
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

    def _gdn_local(_anchor: jax.Array) -> dict[str, jax.Array]:
        return {
            "conv": jnp.zeros((loc.conv_k - 1, loc.c_qkv_local), dtype=dtype),
            "rec": jnp.zeros((loc.h_v_local, loc.hd_gdn, loc.hd_gdn), dtype=jnp.float32),
        }

    def _hc_local(_anchor: jax.Array) -> jax.Array:
        return jnp.zeros((1, loc.hidden_size), dtype=dtype)

    alloc_kv_raw = jit_fn(
        lambda a: jax.shard_map(_kv_local, mesh=mesh, in_specs=(_R,), out_specs=kv_sp, check_vma=False)(a),
        "alloc_kv",
        (),
    )
    alloc_gdn_raw = jit_fn(
        lambda a: jax.shard_map(_gdn_local, mesh=mesh, in_specs=(_R,), out_specs=gdn_sp, check_vma=False)(a),
        "alloc_gdn",
        (),
    )
    alloc_hc_raw = jit_fn(
        lambda a: jax.shard_map(_hc_local, mesh=mesh, in_specs=(_R,), out_specs=_R, check_vma=False)(a),
        "alloc_h_carry",
        (),
    )
    return (
        lambda: alloc_kv_raw(anchor),
        lambda: alloc_gdn_raw(anchor),
        lambda: alloc_hc_raw(anchor),
    )


_ALLOC_PROG_CACHE: dict[tuple[Any, ...], tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]] = {}
_MAX_ALLOC_CACHE_ENTRIES = 16


def _get_standalone_alloc_progs(
    cfg: Cfg,
    mesh: Mesh,
    dtype: jnp.dtype,
) -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    n_kv = int(mesh.shape["kv"])
    n_rep = int(mesh.shape["rep"])
    loc = cfg.local(n_kv=n_kv, n_rep=n_rep)
    key = (
        tuple(mesh.devices.flat),
        mesh.axis_names,
        n_kv,
        n_rep,
        cfg.kv_dtype,
        loc.h_kv_local,
        loc.max_len,
        loc.head_dim,
        loc.conv_k,
        loc.c_qkv_local,
        loc.h_v_local,
        loc.hd_gdn,
        loc.hidden_size,
        str(jnp.dtype(dtype)),
    )
    progs = _ALLOC_PROG_CACHE.get(key)
    if progs is None:
        if len(_ALLOC_PROG_CACHE) >= _MAX_ALLOC_CACHE_ENTRIES:
            _ALLOC_PROG_CACHE.pop(next(iter(_ALLOC_PROG_CACHE)))
        progs = _make_alloc_programs(cfg, loc, mesh, dtype, _default_jit)
        _ALLOC_PROG_CACHE[key] = progs
    return progs


def alloc_empty_cache(
    cfg: Cfg,
    mesh: Mesh,
    *,
    has_mtp: bool | None = None,
    dtype: jnp.dtype = jnp.bfloat16,
) -> dict[str, Any]:
    """Allocate an empty sharded cache set directly in device HBM using 3 cached programs."""
    if has_mtp is None:
        has_mtp = cfg.num_nextn_predict_layers > 0
    cfg.validate_for_mesh(int(mesh.shape["kv"]), int(mesh.shape["rep"]))

    alloc_kv, alloc_gdn, alloc_hc = _get_standalone_alloc_progs(cfg, mesh, dtype)
    kv_list = [alloc_kv() for _ in range(cfg.num_superblocks)]
    gdn_list = [
        [alloc_gdn() for _ in range(cfg.gdn_per_block)]
        for _ in range(cfg.num_superblocks)
    ]
    mtp_kv = alloc_kv() if has_mtp else None
    h_carry = alloc_hc() if has_mtp else None
    return {
        "kv": kv_list,
        "gdn": gdn_list,
        "mtp_kv": mtp_kv,
        "h_carry": h_carry,
    }


def delete_cache(cache: Any) -> None:
    """Explicitly release all live JAX device buffers held by a sequence cache or slice PyTree."""
    for leaf in jax.tree_util.tree_leaves(cache):
        if isinstance(leaf, jax.Array) and not leaf.is_deleted():
            leaf.delete()


# ---------------------------------------------------------------------------
# On-chip sampling: exact chunked_top_k, dynamic top_k + top_p, spec_accept
# ---------------------------------------------------------------------------


def chunked_top_k(z: jax.Array, k: int, *, chunk_size: int = 2048) -> tuple[jax.Array, jax.Array]:
    """Exact top-k along axis -1 of fp32[N, V_local] via chunked lax.top_k + merge scan.

    Avoids sorting 31,040 vocab elements at once on TPU while remaining 100% exact
    (guaranteed identical values and strictly distinct in-range indices even on -inf/NaN rows).
    """
    n_rows, v_local = z.shape
    if k <= 0 or k > v_local:
        raise ValueError(f"chunked_top_k requires 1 <= k <= V_local ({v_local}), got k={k}")

    z32 = z.astype(jnp.float32)
    z32 = jnp.where(jnp.isnan(z32), -jnp.inf, z32)
    chunk = max(int(chunk_size), 2 * k)
    if v_local <= chunk or k >= v_local:
        vals, idx = lax.top_k(z32, k)
        return vals, idx.astype(jnp.int32)

    pad = (chunk - (v_local % chunk)) % chunk
    z_pad = jnp.pad(z32, ((0, 0), (0, pad)), constant_values=-jnp.inf) if pad > 0 else z32
    n_chunks = (v_local + pad) // chunk
    z_chunks = z_pad.reshape(n_rows, n_chunks, chunk).swapaxes(0, 1)  # [n_chunks, N, chunk]
    chunk_bases = jnp.arange(n_chunks, dtype=jnp.int32) * jnp.int32(chunk)

    # Peel chunk 0 (guaranteed in-range 0..chunk-1 < v_local with zero -inf padding) so carry
    # always holds k strictly distinct valid indices even when < k finite logits exist.
    init_v, init_i = lax.top_k(z_chunks[0], k)
    init_i = init_i.astype(jnp.int32)

    def _merge(carry: tuple[jax.Array, jax.Array], item: tuple[jax.Array, jax.Array]):
        best_v, best_i = carry
        z_c, base = item
        cv, ci = lax.top_k(z_c, k)
        ci = ci.astype(jnp.int32) + base
        cand_v = jnp.concatenate([best_v, cv], axis=1)  # [N, 2k]
        cand_i = jnp.concatenate([best_i, ci], axis=1)  # [N, 2k]
        new_v, sel = lax.top_k(cand_v, k)
        new_i = jnp.take_along_axis(cand_i, sel, axis=1)
        return (new_v, new_i), None

    (out_v, out_i), _ = lax.scan(_merge, (init_v, init_i), (z_chunks[1:], chunk_bases[1:]))
    return out_v, out_i


def _f32_to_ordered_u32(x: jax.Array) -> jax.Array:
    """Bijective order-preserving IEEE-754 float32 -> uint32 map (normalizes -0.0 == +0.0)."""
    x_norm = jnp.where(x == 0.0, jnp.float32(0.0), x.astype(jnp.float32))
    u = lax.bitcast_convert_type(x_norm, jnp.uint32)
    return jnp.where((u & jnp.uint32(0x80000000)) != 0, ~u, u ^ jnp.uint32(0x80000000))


def _candidates(
    z_local: jax.Array,
    temperature: jax.Array | float,
    top_p: jax.Array | float,
    top_k: jax.Array | int = 0,
    *,
    n_cand: int = 2048,
    topk_chunk_size: int = 2048,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build filtered candidate log-weights on-chip inside shard_map.

    - Uses exact global top-n_cand for compact draft pools (n_cand <= 128) so Chip-0-heavy
      BPE tokens are never truncated below top_k.
    - Sanitizes NaN logits -> -inf before candidate selection.
    - Applies exact 32-bit IEEE-754 uint32 radix search via lax.fori_loop for dynamic top_k
      strictly BEFORE softmax and 24-step lax.fori_loop top_p bisection.
    """
    n_rows, v_local = z_local.shape
    tp = tp_size_local()
    z32_clean = jnp.where(jnp.isnan(z_local.astype(jnp.float32)), -jnp.inf, z_local.astype(jnp.float32))

    if n_cand <= 128 and tp > 1:
        kc = min(n_cand, v_local)
        vals_l, idx_l = chunked_top_k(z32_clean, kc, chunk_size=topk_chunk_size)
        gidx_l = idx_l.astype(jnp.int32) + chip_rank() * jnp.int32(v_local)
        vals_all = all_gather_tp(vals_l, axis=1)
        gidx_all = all_gather_tp(gidx_l, axis=1)
        k_glob = min(n_cand, vals_all.shape[1])
        vals, sel = lax.top_k(vals_all, k_glob)
        gidx = jnp.take_along_axis(gidx_all, sel, axis=1)
    else:
        kc = min(max(1, n_cand // tp), v_local)
        vals_l, idx_l = chunked_top_k(z32_clean, kc, chunk_size=topk_chunk_size)
        gidx_l = idx_l.astype(jnp.int32) + chip_rank() * jnp.int32(v_local)
        vals = all_gather_tp(vals_l, axis=1)  # fp32[N, C]
        gidx = all_gather_tp(gidx_l, axis=1)  # int32[N, C]

    vals = jnp.where(jnp.isnan(vals), -jnp.inf, vals)
    c_size = vals.shape[1]

    gi = jnp.argmax(vals, axis=1).astype(jnp.int32)  # [N]
    greedy = jnp.take_along_axis(gidx, gi[:, None], axis=1)[:, 0]  # int32[N]
    is_argmax = jnp.arange(c_size, dtype=jnp.int32)[None, :] == gi[:, None]  # bool[N, C]

    temp_2d = jnp.reshape(jnp.asarray(temperature, jnp.float32), (-1, 1))
    top_p_2d = jnp.clip(jnp.reshape(jnp.asarray(top_p, jnp.float32), (-1, 1)), 0.0, 1.0)
    top_k_2d = jnp.reshape(jnp.asarray(top_k, jnp.int32), (-1, 1))
    for cname, arr_2d in (("temperature", temp_2d), ("top_p", top_p_2d), ("top_k", top_k_2d)):
        if arr_2d.shape[0] not in (1, n_rows):
            raise ValueError(f"{cname} batch size {arr_2d.shape[0]} incompatible with logits rows {n_rows}")

    # --- 1. Exact dynamic top_k BEFORE softmax / top_p (32-bit IEEE-754 uint32 radix search) ---
    k_eff = jnp.where(top_k_2d <= jnp.int32(0), jnp.int32(c_size), jnp.minimum(top_k_2d, jnp.int32(c_size)))
    ord_u = _f32_to_ordered_u32(vals)

    def _radix_step(i: jax.Array, thr: jax.Array) -> jax.Array:
        bit = jnp.uint32(1) << jnp.uint32(31 - i)
        cand_thr = thr | bit
        cnt = jnp.sum(ord_u >= cand_thr, axis=1, keepdims=True)
        return jnp.where(cnt >= k_eff, cand_thr, thr)

    thr_u = lax.fori_loop(0, 32, _radix_step, jnp.zeros((n_rows, 1), dtype=jnp.uint32))
    strict_above = ord_u > thr_u
    n_strict = jnp.sum(strict_above, axis=1, keepdims=True)
    ties = ord_u == thr_u
    tie_rank = jnp.cumsum(ties.astype(jnp.int32), axis=1)
    rem = jnp.maximum(k_eff - n_strict, jnp.int32(0))
    keep_k = strict_above | (ties & (tie_rank <= rem))
    keep_k = jnp.where(k_eff >= jnp.int32(c_size), jnp.ones_like(keep_k), keep_k)
    keep_k = keep_k | is_argmax

    # --- 2. Stable fp32 softmax + 24-step top_p bisection over keep_k ---
    t_safe = jnp.where(temp_2d > 0.0, temp_2d, 1.0)
    scaled = jnp.where(keep_k, vals / t_safe, -jnp.inf)
    max_s = jnp.max(scaled, axis=1, keepdims=True)
    max_s = jnp.where(jnp.isfinite(max_s), max_s, 0.0)
    lp0 = scaled - max_s
    p0 = jnp.where(keep_k, jnp.exp(lp0), 0.0)
    p = p0 / jnp.maximum(jnp.sum(p0, axis=1, keepdims=True), 1e-12)

    def _topp_step(_i: jax.Array, state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo_s, hi_s = state
        mid_p = 0.5 * lo_s + 0.5 * hi_s
        ok = jnp.sum(jnp.where(p >= mid_p, p, 0.0), axis=1, keepdims=True) >= top_p_2d
        return jnp.where(ok, mid_p, lo_s), jnp.where(ok, hi_s, mid_p)

    lo_p, _ = lax.fori_loop(
        0,
        24,
        _topp_step,
        (jnp.zeros((n_rows, 1), dtype=jnp.float32), jnp.max(p, axis=1, keepdims=True)),
    )
    thr_p = jnp.where(top_p_2d >= 1.0, 0.0, lo_p)

    keep = keep_k & ((p >= thr_p) | is_argmax)
    lp = jnp.where(keep, lp0, -jnp.inf)
    return gidx, lp, greedy, gi, temp_2d


def device_sample(
    z_local: jax.Array,
    temperature: jax.Array | float,
    top_p: jax.Array | float,
    top_k: jax.Array | int,
    key: jax.Array,
    *,
    n_cand: int = 2048,
    topk_chunk_size: int = 2048,
) -> jax.Array:
    """Sample one int32 token per row on-chip inside shard_map (temperature <= 0 -> exact argmax)."""
    gidx, lp, greedy, _, temp_2d = _candidates(
        z_local, temperature, top_p, top_k, n_cand=n_cand, topk_chunk_size=topk_chunk_size
    )
    draw = jax.random.categorical(key, lp, axis=1)
    sampled = jnp.take_along_axis(gidx, draw[:, None], axis=1)[:, 0]
    return jnp.where(temp_2d[:, 0] > 0.0, sampled, greedy).astype(jnp.int32)


def device_probs(
    z_local: jax.Array,
    temperature: jax.Array | float,
    top_p: jax.Array | float,
    top_k: jax.Array | int = 0,
    *,
    n_cand: int = 2048,
    topk_chunk_size: int = 2048,
) -> tuple[jax.Array, jax.Array]:
    """Return on-chip truncated sampling distribution (gidx int32[N, C], p fp32[N, C])."""
    gidx, lp, _, gi, temp_2d = _candidates(
        z_local, temperature, top_p, top_k, n_cand=n_cand, topk_chunk_size=topk_chunk_size
    )
    p = jax.nn.softmax(lp, axis=1)
    onehot = (jnp.arange(gidx.shape[1], dtype=jnp.int32)[None, :] == gi[:, None]).astype(jnp.float32)
    return gidx, jnp.where(temp_2d > 0.0, p, onehot)


def spec_accept(
    gidx: jax.Array,
    p: jax.Array,
    drafts: jax.Array,
    cand: jax.Array,
    q: jax.Array,
    k_u: jax.Array,
    k_r: jax.Array,
    *,
    stop_ids: jax.Array | tuple[int, ...] = (),
) -> tuple[jax.Array, jax.Array]:
    """Lossless Leviathan et al. (2023) rejection sampling crossing ONLY at rejection index a[b].

    `stop_ids` accepts either a runtime `int32[S]` tensor padded with `-1` (preferred for AOT
    single-program compilation) or a Python tuple of stop token IDs.
    """
    bsz, t_ver, _ = p.shape
    k_d = cand.shape[-1]
    d = drafts.astype(jnp.int32)  # [B, T-1]
    b_idx = jnp.arange(bsz, dtype=jnp.int32)

    p_d = jnp.sum(jnp.where(gidx[:, :-1] == d[..., None], p[:, :-1], 0.0), axis=-1)  # [B, T-1]
    q_d = jnp.sum(jnp.where(cand == d[..., None], q, 0.0), axis=-1)  # [B, T-1]
    u = jax.random.uniform(k_u, (bsz, t_ver - 1), dtype=jnp.float32)
    acc = u * q_d < p_d

    if isinstance(stop_ids, jax.Array):
        is_stop = jnp.any(d[..., None] == stop_ids.astype(jnp.int32)[None, None, :], axis=-1)
        ok = acc & (~is_stop)
    elif len(stop_ids) > 0:
        s_arr = jnp.asarray(stop_ids, dtype=jnp.int32)
        is_stop = jnp.any(d[..., None] == s_arr[None, None, :], axis=-1)
        ok = acc & (~is_stop)
    else:
        ok = acc
    a = jnp.sum(jnp.cumprod(ok.astype(jnp.int32), axis=1), axis=1).astype(jnp.int32)  # [B] in {0..T-1}

    # Gather target (gidx_a, p_a) and draft (cand_a, q_a) strictly at rejection position a[b]
    gidx_a = gidx[b_idx, a]  # int32[B, C]
    p_a = p[b_idx, a]  # fp32[B, C]
    cand_pad = jnp.concatenate([cand.astype(jnp.int32), jnp.full((bsz, 1, k_d), -1, dtype=jnp.int32)], axis=1)
    q_pad = jnp.concatenate([q.astype(jnp.float32), jnp.zeros((bsz, 1, k_d), dtype=jnp.float32)], axis=1)
    cand_a = cand_pad[b_idx, a]  # int32[B, K_d]
    q_a = q_pad[b_idx, a]  # fp32[B, K_d]

    q_on_a = jnp.sum(jnp.where(gidx_a[:, :, None] == cand_a[:, None, :], q_a[:, None, :], 0.0), axis=-1)  # [B, C]
    r = jnp.maximum(p_a - q_on_a, 0.0)
    r = jnp.where(jnp.sum(r, axis=-1, keepdims=True) > 1e-12, r, p_a)
    log_r = jnp.where(r > 0.0, jnp.log(jnp.maximum(r, 1e-30)), -jnp.inf)
    draw_idx = jax.random.categorical(k_r, log_r, axis=-1)
    x_a = gidx_a[b_idx, draw_idx]

    d_pad = jnp.concatenate([d, jnp.zeros((bsz, 1), dtype=jnp.int32)], axis=1)
    acc_pad = jnp.concatenate([acc, jnp.zeros((bsz, 1), dtype=bool)], axis=1)
    stopped = acc_pad[b_idx, a]
    bonus = jnp.where(stopped, d_pad[b_idx, a], x_a).astype(jnp.int32)
    return a, bonus


class DeviceSampler:
    """Host handle for replicated on-chip sampling parameters and PRNG state."""

    def __init__(
        self,
        temperature: float | Sequence[float] | np.ndarray = 1.0,
        top_p: float | Sequence[float] | np.ndarray = 0.95,
        top_k: int | Sequence[int] | np.ndarray = 20,
        seed: int | None = None,
    ) -> None:
        self.seed = int(np.random.SeedSequence(seed).generate_state(1)[0]) if seed is None else int(seed)
        self._mesh: Mesh | None = None
        self._key: jax.Array | None = None
        self._placed_by_bsz: dict[int | None, tuple[jax.Array, jax.Array, jax.Array]] = {}
        self.set(temperature, top_p, top_k)

    def set(
        self,
        temperature: float | Sequence[float] | np.ndarray,
        top_p: float | Sequence[float] | np.ndarray,
        top_k: int | Sequence[int] | np.ndarray = 0,
    ) -> None:
        """Validate and update sampling controls (scalar or 1D [B]); placed lazily on bind_rows()."""
        temp = np.asarray(temperature, dtype=np.float32)
        tp = np.asarray(top_p, dtype=np.float32)
        tk = np.asarray(top_k, dtype=np.int32)
        for name, arr in (("temperature", temp), ("top_p", tp), ("top_k", tk)):
            if arr.ndim > 1:
                raise ValueError(f"DeviceSampler.{name} must be scalar or 1D, got shape {arr.shape}")
        if not np.all(np.isfinite(temp)):
            raise ValueError("DeviceSampler.temperature must be finite")
        if not np.all(np.isfinite(tp)) or np.any(tp < 0.0):
            raise ValueError("DeviceSampler.top_p must be finite and >= 0")

        vec_lens = {arr.shape[0] for arr in (temp, tp, tk) if arr.ndim == 1}
        if 0 in vec_lens:
            raise ValueError("DeviceSampler 1D controls must be non-empty")
        non_unit = {n for n in vec_lens if n != 1}
        if len(non_unit) > 1:
            raise ValueError(f"Incompatible 1D control lengths in DeviceSampler: {sorted(vec_lens)}")

        self.temperature = temp
        self.top_p = tp
        self.top_k = tk
        self._placed_by_bsz = {}

    @staticmethod
    def _broadcast_1d(arr: np.ndarray, bsz: int, name: str) -> np.ndarray:
        if arr.ndim == 0:
            return np.full((bsz,), arr.item(), dtype=arr.dtype)
        if arr.shape[0] == 1:
            return np.full((bsz,), arr[0].item(), dtype=arr.dtype)
        if arr.shape[0] == bsz:
            return arr
        raise ValueError(f"DeviceSampler.{name} has length {arr.shape[0]}, expected 1 or {bsz}")

    def _ensure_key(self, mesh: Mesh) -> jax.Array:
        sh = NamedSharding(mesh, _R)
        if self._mesh is not mesh or self._key is None:
            self._mesh = mesh
            self._key = jax.device_put(jax.random.PRNGKey(self.seed), sh)
            self._placed_by_bsz = {}
        return self._key

    def bind_rows(self, mesh: Mesh, bsz: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return canonical 1D `(bsz,)` replicated (temperature, top_p, top_k) + PRNG key on `mesh`."""
        if bsz <= 0:
            raise ValueError(f"bsz must be >= 1, got {bsz}")
        key = self._ensure_key(mesh)
        placed = self._placed_by_bsz.get(bsz)
        if placed is None:
            sh = NamedSharding(mesh, _R)
            placed = (
                jax.device_put(self._broadcast_1d(self.temperature, bsz, "temperature"), sh),
                jax.device_put(self._broadcast_1d(self.top_p, bsz, "top_p"), sh),
                jax.device_put(self._broadcast_1d(self.top_k, bsz, "top_k"), sh),
            )
            self._placed_by_bsz[bsz] = placed
        return placed[0], placed[1], placed[2], key

    def bind(self, mesh: Mesh) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return replicated (temperature, top_p, top_k, key) preserving stored rank."""
        key = self._ensure_key(mesh)
        placed = self._placed_by_bsz.get(None)
        if placed is None:
            sh = NamedSharding(mesh, _R)
            placed = (
                jax.device_put(self.temperature, sh),
                jax.device_put(self.top_p, sh),
                jax.device_put(self.top_k, sh),
            )
            self._placed_by_bsz[None] = placed
        return placed[0], placed[1], placed[2], key

    def advance(self, next_key: jax.Array) -> None:
        """Update on-chip PRNG key returned by a compiled sampling program."""
        self._key = next_key


# ---------------------------------------------------------------------------
# Qwen38Engine: 1 super-block program x 16, on-chip sampling, 3-phase MTP, SnapStore
# ---------------------------------------------------------------------------


class Qwen38Engine:
    """2D ('kv', 'rep') sharded JAX/Pallas engine for Qwen/Qwen3.8-27B."""

    def __init__(
        self,
        cfg: Cfg,
        params: dict[str, Any],
        specs: dict[str, Any],
        mesh: Mesh,
        *,
        jit_wrapper: JitWrapper | None = None,
        n_cand_target: int = 2048,
        n_cand_draft: int = 64,
        topk_chunk_size: int = 2048,
        interpret: bool | None = None,
        act_dtype: jnp.dtype = jnp.bfloat16,
    ) -> None:
        self.cfg = cfg
        self.mesh = mesh
        n_kv = int(mesh.shape["kv"])
        n_rep = int(mesh.shape["rep"])
        self.loc: LocalCfg = cfg.local(n_kv=n_kv, n_rep=n_rep)
        self.params = params
        self.specs = specs
        self.has_mtp = params.get("mtp") is not None and cfg.num_nextn_predict_layers > 0
        self.n_cand_target = int(n_cand_target)
        self.n_cand_draft = int(n_cand_draft)
        self.topk_chunk_size = int(topk_chunk_size)
        self.act_dtype = act_dtype
        self.interpret = (mesh.devices.flat[0].platform == "cpu") if interpret is None else bool(interpret)
        self._jit: JitWrapper = _default_jit if jit_wrapper is None else jit_wrapper
        self._programs: dict[tuple[Any, ...], Callable[..., Any]] = {}

    def aot_context(self) -> dict[str, Any]:
        """Return canonical compile-time configuration dictionary closed over by AOT programs."""
        return {
            "class": type(self).__name__,
            "cfg": self.cfg,
            "loc": self.loc,
            "has_mtp": bool(self.has_mtp),
            "n_cand_target": int(self.n_cand_target),
            "n_cand_draft": int(self.n_cand_draft),
            "topk_chunk_size": int(self.topk_chunk_size),
            "interpret": bool(self.interpret),
            "act_dtype": jnp.dtype(self.act_dtype),
            "mesh_shape": dict(self.mesh.shape),
            "mesh_axes": tuple(self.mesh.axis_names),
        }

    def _get_alloc_progs(
        self,
    ) -> tuple[Callable[[], dict[str, jax.Array]], Callable[[], dict[str, jax.Array]], Callable[[], jax.Array]]:
        progs = self._programs.get(("alloc_progs",))
        if progs is None:
            progs = _make_alloc_programs(self.cfg, self.loc, self.mesh, self.act_dtype, self._jit)
            self._programs[("alloc_progs",)] = progs
        return progs

    def alloc_cache(self) -> dict[str, Any]:
        """Allocate a fresh sharded cache set on `self.mesh` using 3 cached AOT programs."""
        alloc_kv, alloc_gdn, alloc_hc = self._get_alloc_progs()
        kv_list = [alloc_kv() for _ in range(self.cfg.num_superblocks)]
        gdn_list = [
            [alloc_gdn() for _ in range(self.cfg.gdn_per_block)]
            for _ in range(self.cfg.num_superblocks)
        ]
        mtp_kv = alloc_kv() if self.has_mtp else None
        h_carry = alloc_hc() if self.has_mtp else None
        return {
            "kv": kv_list,
            "gdn": gdn_list,
            "mtp_kv": mtp_kv,
            "h_carry": h_carry,
        }

    def _get_prog(self, key: tuple[Any, ...], builder: Callable[[], Callable[..., Any]]) -> Callable[..., Any]:
        prog = self._programs.get(key)
        if prog is None:
            prog = builder()
            self._programs[key] = prog
        return prog

    def _smap(self, fn: Callable[..., Any], in_specs: Any, out_specs: Any) -> Callable[..., Any]:
        return jax.shard_map(fn, mesh=self.mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)

    # ---- Program builders (1 super-block program compiled once, invoked num_superblocks times) ----

    def _build_embed(self, name: str) -> Callable[..., Any]:
        emb_sp = self.specs["embed"]

        def _fn(tokens: jax.Array, embed_w: jax.Array) -> jax.Array:
            return self._smap(embed_lookup, (_R, emb_sp), _R)(tokens, embed_w)

        return self._jit(_fn, name, ())

    def _build_verify_embed_rows(self, bsz: int) -> Callable[..., Any]:
        """Fuse [anchor, drafts] concat + vocab-sharded embed_lookup inside 1 AOT program."""
        emb_sp = self.specs["embed"]

        def _fn(anchor_toks: jax.Array, drafts: jax.Array, embed_w: jax.Array) -> jax.Array:
            def _local(anc_l: jax.Array, dr_l: jax.Array, emb_l: jax.Array) -> jax.Array:
                toks_4 = jnp.concatenate([anc_l.astype(jnp.int32)[:, None], dr_l.astype(jnp.int32)], axis=1)
                return embed_lookup(toks_4, emb_l)

            return self._smap(_local, (_R, _R, emb_sp), _R)(anchor_toks, drafts, embed_w)

        return self._jit(_fn, f"verify_embed_rows_b{bsz}", ())

    def _build_prefill_block(self, mode: str, t_len: int) -> Callable[..., Any]:
        blk_sp = self.specs["blocks"][0]
        kv_sp = kv_layer_spec(self.cfg)
        gdn_sp = [gdn_layer_spec() for _ in range(self.cfg.gdn_per_block)]
        loc = self.loc
        interpret = self.interpret

        def _fn(x, block_p, kv_c, gdn_s, pos, valid_len):
            def _local(x_l, bp_l, kv_l, g_l, p_l, v_l):
                x_o, n_kv, n_g, _ = superblock_forward(
                    x_l,
                    bp_l,
                    kv_l,
                    g_l,
                    p_l,
                    v_l,
                    loc,
                    tp_reduce=tp_psum,
                    mode=mode,
                    hist=False,
                    use_dynamic_slice=False,
                    interpret=interpret,
                )
                return x_o, n_kv, n_g

            return self._smap(_local, (_R, blk_sp, kv_sp, gdn_sp, _R, _R), (_R, kv_sp, gdn_sp))(
                x, block_p, kv_c, gdn_s, pos, valid_len
            )

        return self._jit(_fn, f"prefill_block_{mode}_t{t_len}", (2, 3))

    def _build_prefill_head(self, with_mtp: bool, t_len: int) -> Callable[..., Any]:
        norm_sp = self.specs["norm"]
        lm_sp = self.specs["lm_head"]
        loc = self.loc

        if not with_mtp:
            def _fn(x, norm_w, lm_w, valid_len):
                def _local(x_l, nw_l, lmw_l, v_l):
                    h_norm = rmsnorm_zero(x_l, nw_l, loc.rms_norm_eps)
                    last_idx = jnp.clip(v_l - jnp.int32(1), jnp.int32(0), jnp.int32(x_l.shape[0] - 1))
                    logits_last = dot_t(h_norm[last_idx][None, :], lmw_l)  # fp32[1, V_local]
                    return logits_last

                return self._smap(_local, (_R, norm_sp, lm_sp, _R), P(None, _TP_AXIS))(x, norm_w, lm_w, valid_len)

            return self._jit(_fn, f"prefill_head_t{t_len}", ())

        emb_sp = self.specs["embed"]
        mtp_sp = self.specs["mtp"]
        kv_sp = kv_layer_spec(self.cfg)

        def _fn_mtp(tokens, x, h_carry, mtp_kv, embed_w, norm_w, lm_w, mtp_p, pos, valid_len):
            def _local(tok_l, x_l, hc_l, mkv_l, emb_l, nw_l, lmw_l, mp_l, p_l, v_l):
                h_norm = rmsnorm_zero(x_l, nw_l, loc.rms_norm_eps)
                h_for_mtp = h_norm if loc.mtp_h_post_norm else x_l
                new_mkv, new_hc = mtp_prefill_chunk(tok_l, h_for_mtp, hc_l, emb_l, mp_l, mkv_l, p_l, v_l, loc)
                last_idx = jnp.clip(v_l - jnp.int32(1), jnp.int32(0), jnp.int32(x_l.shape[0] - 1))
                logits_last = dot_t(h_norm[last_idx][None, :], lmw_l)  # fp32[1, V_local]
                return logits_last, new_mkv, new_hc

            return self._smap(
                _local,
                (_R, _R, _R, kv_sp, emb_sp, norm_sp, lm_sp, mtp_sp, _R, _R),
                (P(None, _TP_AXIS), kv_sp, _R),
            )(tokens, x, h_carry, mtp_kv, embed_w, norm_w, lm_w, mtp_p, pos, valid_len)

        return self._jit(_fn_mtp, f"prefill_head_mtp_t{t_len}", (3,))

    def _build_sample_logits(self) -> Callable[..., Any]:
        n_cand = self.n_cand_target
        chunk_sz = self.topk_chunk_size

        def _fn(logits_local, temperature, top_p, top_k, key):
            def _local(z_l, t_l, p_l, k_l, key_l):
                k_draw, next_key = jax.random.split(key_l)
                toks = device_sample(z_l, t_l, p_l, k_l, k_draw, n_cand=n_cand, topk_chunk_size=chunk_sz)
                return toks, next_key

            return self._smap(_local, (P(None, _TP_AXIS), _R, _R, _R, _R), (_R, _R))(
                logits_local, temperature, top_p, top_k, key
            )

        return self._jit(_fn, "sample_logits", ())

    def _build_decode_block_rows(self, bsz: int) -> Callable[..., Any]:
        blk_sp = self.specs["blocks"][0]
        kv_sp = [kv_layer_spec(self.cfg) for _ in range(bsz)]
        gdn_sp = [[gdn_layer_spec() for _ in range(bsz)] for _ in range(self.cfg.gdn_per_block)]
        loc = self.loc
        interpret = self.interpret

        def _fn(x, block_p, kv_caches, gdn_per_layer, positions, valid_lens):
            def _local(x_l, bp_l, kvs_l, g_l, pos_l, val_l):
                x_o, n_kvs, n_g, _ = superblock_forward_rows(
                    x_l,
                    bp_l,
                    kvs_l,
                    g_l,
                    pos_l,
                    val_l,
                    loc,
                    tp_reduce=tp_psum,
                    hist=False,
                    use_dynamic_slice=True,
                    interpret=interpret,
                )
                return x_o, n_kvs, n_g

            return self._smap(_local, (_R, blk_sp, kv_sp, gdn_sp, _R, _R), (_R, kv_sp, gdn_sp))(
                x, block_p, kv_caches, gdn_per_layer, positions, valid_lens
            )

        return self._jit(_fn, f"decode_block_rows_b{bsz}", (2, 3))

    def _build_decode_head_rows(self, bsz: int, with_mtp: bool) -> Callable[..., Any]:
        norm_sp = self.specs["norm"]
        lm_sp = self.specs["lm_head"]
        loc = self.loc
        n_cand = self.n_cand_target
        chunk_sz = self.topk_chunk_size

        if not with_mtp:
            def _fn(x, norm_w, lm_w, temperature, top_p, top_k, key):
                def _local(x_l, nw_l, lmw_l, t_l, p_l, k_l, key_l):
                    h_norm = rmsnorm_zero(x_l[:, 0, :], nw_l, loc.rms_norm_eps)
                    logits_l = dot_t(h_norm, lmw_l)
                    k_draw, next_key = jax.random.split(key_l)
                    toks = device_sample(logits_l, t_l, p_l, k_l, k_draw, n_cand=n_cand, topk_chunk_size=chunk_sz)
                    return toks, next_key

                return self._smap(_local, (_R, norm_sp, lm_sp, _R, _R, _R, _R), (_R, _R))(
                    x, norm_w, lm_w, temperature, top_p, top_k, key
                )

            return self._jit(_fn, f"decode_head_rows_b{bsz}", ())

        emb_sp = self.specs["embed"]
        mtp_sp = self.specs["mtp"]
        kv_sp = [kv_layer_spec(self.cfg) for _ in range(bsz)]
        hc_sp = [_R for _ in range(bsz)]

        def _fn_mtp(tokens_2d, x, mtp_kvs, h_carries, embed_w, norm_w, lm_w, mtp_p, positions, temperature, top_p, top_k, key):
            def _local(tok2d_l, x_l, mkvs_l, hcs_l, emb_l, nw_l, lmw_l, mp_l, pos_l, t_l, p_l, k_l, key_l):
                h_norm = rmsnorm_zero(x_l, nw_l, loc.rms_norm_eps)
                h_for_mtp = h_norm if loc.mtp_h_post_norm else x_l
                logits_l = dot_t(h_norm[:, 0, :], lmw_l)
                k_draw, next_key = jax.random.split(key_l)
                next_toks = device_sample(logits_l, t_l, p_l, k_l, k_draw, n_cand=n_cand, topk_chunk_size=chunk_sz)
                # Sync MTP KV cache at slot pos[b] - 1 (no lm_head) and advance h_carry[b] = h_backbone[b]
                new_mkvs, new_hcs = mtp_sync_step_rows(tok2d_l[:, 0], hcs_l, h_for_mtp, emb_l, mp_l, mkvs_l, pos_l, loc)
                return next_toks, new_mkvs, new_hcs, next_key

            return self._smap(
                _local,
                (_R, _R, kv_sp, hc_sp, emb_sp, norm_sp, lm_sp, mtp_sp, _R, _R, _R, _R, _R),
                (_R, kv_sp, hc_sp, _R),
            )(tokens_2d, x, mtp_kvs, h_carries, embed_w, norm_w, lm_w, mtp_p, positions, temperature, top_p, top_k, key)

        return self._jit(_fn_mtp, f"decode_head_sync_rows_b{bsz}", (2,))

    def _build_mtp_start_rows(self, bsz: int) -> Callable[..., Any]:
        emb_sp = self.specs["embed"]
        lm_sp = self.specs["lm_head"]
        mtp_sp = self.specs["mtp"]
        kv_sp = [kv_layer_spec(self.cfg) for _ in range(bsz)]
        hc_sp = [_R for _ in range(bsz)]
        loc = self.loc
        n_cand_d = self.n_cand_draft
        chunk_sz = self.topk_chunk_size

        def _probs(z_l, t_l, p_l, k_l, n_cand):
            return device_probs(z_l, t_l, p_l, k_l, n_cand=n_cand, topk_chunk_size=chunk_sz)

        def _fn(anchor_toks, mtp_kvs, h_carries, embed_w, lm_w, mtp_p, positions, temperature, top_p, top_k, key):
            def _local(anc_l, mkvs_l, hcs_l, emb_l, lmw_l, mp_l, pos_l, t_l, p_l, k_l, key_l):
                return mtp_start_rows_local(
                    anc_l,
                    hcs_l,
                    emb_l,
                    lmw_l,
                    mp_l,
                    mkvs_l,
                    pos_l,
                    t_l,
                    p_l,
                    k_l,
                    key_l,
                    loc,
                    probs_fn=_probs,
                    n_cand_draft=n_cand_d,
                )

            return self._smap(
                _local,
                (_R, kv_sp, hc_sp, emb_sp, lm_sp, mtp_sp, _R, _R, _R, _R, _R),
                (_R, _R, _R, kv_sp, _R),
            )(anchor_toks, mtp_kvs, h_carries, embed_w, lm_w, mtp_p, positions, temperature, top_p, top_k, key)

        return self._jit(_fn, f"mtp_start_rows_b{bsz}", (1,))

    def _build_verify_block_rows(self, bsz: int) -> Callable[..., Any]:
        """Phase 1 of MTP: kv_caches DONATED, gdn_states NOT DONATED, returns kins."""
        blk_sp = self.specs["blocks"][0]
        kv_sp = [kv_layer_spec(self.cfg) for _ in range(bsz)]
        gdn_sp = [[gdn_layer_spec() for _ in range(bsz)] for _ in range(self.cfg.gdn_per_block)]
        kin_one = kin_layer_spec()
        kins_sp = [[kin_one for _ in range(bsz)] for _ in range(self.cfg.gdn_per_block)]
        loc = self.loc
        interpret = self.interpret

        def _fn(x, block_p, kv_caches, gdn_per_layer, positions, valid_lens):
            def _local(x_l, bp_l, kvs_l, g_l, pos_l, val_l):
                x_o, n_kvs, _, kins = superblock_forward_rows(
                    x_l,
                    bp_l,
                    kvs_l,
                    g_l,
                    pos_l,
                    val_l,
                    loc,
                    tp_reduce=tp_psum,
                    hist=True,
                    use_dynamic_slice=True,
                    interpret=interpret,
                )
                assert kins is not None
                return x_o, n_kvs, kins

            return self._smap(_local, (_R, blk_sp, kv_sp, gdn_sp, _R, _R), (_R, kv_sp, kins_sp))(
                x, block_p, kv_caches, gdn_per_layer, positions, valid_lens
            )

        # Donate ONLY kv_caches (arg 2); gdn_per_layer (arg 3) MUST remain live for Phase 2!
        return self._jit(_fn, f"verify_block_rows_b{bsz}", (2,))

    def _build_verify_head_rows(self, bsz: int) -> Callable[..., Any]:
        norm_sp = self.specs["norm"]
        lm_sp = self.specs["lm_head"]
        loc = self.loc

        def _fn(x, norm_w, lm_w):
            def _local(x_l, nw_l, lmw_l):
                h_norm = rmsnorm_zero(x_l, nw_l, loc.rms_norm_eps)
                h_for_mtp = h_norm if loc.mtp_h_post_norm else x_l
                logits_l = dot_t(h_norm, lmw_l)  # fp32[B, 4, V_local]
                return h_for_mtp, logits_l

            return self._smap(_local, (_R, norm_sp, lm_sp), (_R, P(None, None, _TP_AXIS)))(x, norm_w, lm_w)

        return self._jit(_fn, f"verify_head_rows_b{bsz}", ())

    def _build_spec_accept_and_replay(self, bsz: int) -> Callable[..., Any]:
        """Phase 2 of MTP: 1 AOT dispatch donating all 48 GDN states across B sequences."""
        n_gdn = self.cfg.num_gdn_layers
        gdn_all_sp = [[gdn_layer_spec() for _ in range(bsz)] for _ in range(n_gdn)]
        kin_one = kin_layer_spec()
        kins_all_sp = [[kin_one for _ in range(bsz)] for _ in range(n_gdn)]
        loc = self.loc
        n_cand_t = self.n_cand_target
        chunk_sz = self.topk_chunk_size

        def _probs(z_l, t_l, p_l, k_l, n_cand):
            return device_probs(z_l, t_l, p_l, k_l, n_cand=n_cand, topk_chunk_size=chunk_sz)

        def _fn(logits_target, drafts, cand, q, gdn_states_all, kins_all, temperature, top_p, top_k, stop_ids_arr, key):
            def _local(z_l, dr_l, ca_l, q_l, gs_l, kn_l, t_l, p_l, k_l, sid_l, key_l):
                return spec_accept_and_replay_local(
                    z_l,
                    dr_l,
                    ca_l,
                    q_l,
                    gs_l,
                    kn_l,
                    t_l,
                    p_l,
                    k_l,
                    sid_l,
                    key_l,
                    loc,
                    probs_fn=_probs,
                    accept_fn=spec_accept,
                    n_cand_target=n_cand_t,
                )

            return self._smap(
                _local,
                (P(None, None, _TP_AXIS), _R, _R, _R, gdn_all_sp, kins_all_sp, _R, _R, _R, _R, _R),
                (_R, _R, gdn_all_sp, _R, _R, _R, _R),
            )(logits_target, drafts, cand, q, gdn_states_all, kins_all, temperature, top_p, top_k, stop_ids_arr, key)

        # Donate gdn_states_all (arg 4) across all 48 GDN layers in 1 AOT dispatch!
        return self._jit(_fn, f"spec_accept_replay_b{bsz}", (4,))

    def _build_mtp_propose_rows(self, bsz: int) -> Callable[..., Any]:
        """Phase 3 of MTP: 1 AOT dispatch donating mtp_kvs, fusing Phase E + d=0..2 + h_carry update."""
        emb_sp = self.specs["embed"]
        lm_sp = self.specs["lm_head"]
        mtp_sp = self.specs["mtp"]
        kv_sp = [kv_layer_spec(self.cfg) for _ in range(bsz)]
        hc_sp = [_R for _ in range(bsz)]
        loc = self.loc
        n_cand_d = self.n_cand_draft
        chunk_sz = self.topk_chunk_size
        carry_dtype = self.act_dtype

        def _probs(z_l, t_l, p_l, k_l, n_cand):
            return device_probs(z_l, t_l, p_l, k_l, n_cand=n_cand, topk_chunk_size=chunk_sz)

        def _fn(
            drafts_prev,
            bonus,
            a,
            h_backbone,
            mtp_kvs,
            embed_w,
            lm_w,
            mtp_p,
            positions,
            temperature,
            top_p,
            top_k,
            k_d0,
            k_d1,
            k_d2,
        ):
            def _local(
                dp_l, bn_l, a_l, hb_l, mkvs_l, emb_l, lmw_l, mp_l, pos_l, t_l, p_l, k_l, kd0, kd1, kd2
            ):
                return mtp_propose_rows_local(
                    dp_l,
                    bn_l,
                    a_l,
                    hb_l,
                    emb_l,
                    lmw_l,
                    mp_l,
                    mkvs_l,
                    pos_l,
                    t_l,
                    p_l,
                    k_l,
                    kd0,
                    kd1,
                    kd2,
                    loc,
                    probs_fn=_probs,
                    n_cand_draft=n_cand_d,
                    carry_dtype=carry_dtype,
                )

            return self._smap(
                _local,
                (_R, _R, _R, _R, kv_sp, emb_sp, lm_sp, mtp_sp, _R, _R, _R, _R, _R, _R, _R),
                (_R, _R, _R, kv_sp, hc_sp),
            )(
                drafts_prev,
                bonus,
                a,
                h_backbone,
                mtp_kvs,
                embed_w,
                lm_w,
                mtp_p,
                positions,
                temperature,
                top_p,
                top_k,
                k_d0,
                k_d1,
                k_d2,
            )

        return self._jit(_fn, f"mtp_propose_rows_b{bsz}", (4,))

    def _build_snapshot_chunk(self, n_kv_layers: int) -> Callable[..., Any]:
        """SnapStore XLA program 1 (NO donation): extract fixed snap_chunk slice from all KV layers."""
        kv_sp = [kv_layer_spec(self.cfg) for _ in range(n_kv_layers)]
        chunk = self.cfg.snap_chunk
        loc = self.loc

        def _fn(kv_layers, chunk_idx):
            def _local(kvs_l, idx_l):
                start = idx_l * jnp.int32(chunk)
                out = []
                for c in kvs_l:
                    if loc.kv_dtype == "int8":
                        kv_s = lax.dynamic_slice(c["kv"], (0, start, 0), (loc.h_kv_local, chunk, loc.head_dim // 2))
                        if loc.h_kv_local == 1:
                            ks_s = lax.dynamic_slice(c["ks"], (start,), (chunk,))
                            vs_s = lax.dynamic_slice(c["vs"], (start,), (chunk,))
                        else:
                            ks_s = lax.dynamic_slice(
                                c["ks"].reshape(loc.h_kv_local, loc.max_len), (0, start), (loc.h_kv_local, chunk)
                            ).reshape(-1)
                            vs_s = lax.dynamic_slice(
                                c["vs"].reshape(loc.h_kv_local, loc.max_len), (0, start), (loc.h_kv_local, chunk)
                            ).reshape(-1)
                        out.append({"kv": kv_s, "ks": ks_s, "vs": vs_s})
                    else:
                        k_s = lax.dynamic_slice(c["k"], (0, start, 0), (loc.h_kv_local, chunk, loc.head_dim))
                        v_s = lax.dynamic_slice(c["v"], (0, start, 0), (loc.h_kv_local, chunk, loc.head_dim))
                        out.append({"k": k_s, "v": v_s})
                return out

            return self._smap(_local, (kv_sp, _R), kv_sp)(kv_layers, chunk_idx)

        return self._jit(_fn, f"snapshot_chunk_l{n_kv_layers}", ())

    def _build_restore_chunk(self, n_kv_layers: int) -> Callable[..., Any]:
        """SnapStore XLA program 2 (WITH donation): write fixed snap_chunk slice into all KV layers."""
        kv_sp = [kv_layer_spec(self.cfg) for _ in range(n_kv_layers)]
        chunk = self.cfg.snap_chunk
        loc = self.loc

        def _fn(kv_layers, slices, chunk_idx):
            def _local(kvs_l, sl_l, idx_l):
                start = idx_l * jnp.int32(chunk)
                out = []
                for c, s in zip(kvs_l, sl_l, strict=True):
                    if loc.kv_dtype == "int8":
                        kv_n = lax.dynamic_update_slice(c["kv"], s["kv"], (0, start, 0))
                        if loc.h_kv_local == 1:
                            ks_n = lax.dynamic_update_slice(c["ks"], s["ks"], (start,))
                            vs_n = lax.dynamic_update_slice(c["vs"], s["vs"], (start,))
                        else:
                            ks_n = lax.dynamic_update_slice(
                                c["ks"].reshape(loc.h_kv_local, loc.max_len),
                                s["ks"].reshape(loc.h_kv_local, chunk),
                                (0, start),
                            ).reshape(-1)
                            vs_n = lax.dynamic_update_slice(
                                c["vs"].reshape(loc.h_kv_local, loc.max_len),
                                s["vs"].reshape(loc.h_kv_local, chunk),
                                (0, start),
                            ).reshape(-1)
                        out.append({"kv": kv_n, "ks": ks_n, "vs": vs_n})
                    else:
                        k_n = lax.dynamic_update_slice(c["k"], s["k"], (0, start, 0))
                        v_n = lax.dynamic_update_slice(c["v"], s["v"], (0, start, 0))
                        out.append({"k": k_n, "v": v_n})
                return out

            return self._smap(_local, (kv_sp, kv_sp, _R), kv_sp)(kv_layers, slices, chunk_idx)

        return self._jit(_fn, f"restore_chunk_l{n_kv_layers}", (0,))

    # ---- Host helpers for cache packing & input validation ----

    def _place_tokens_1d(self, tokens: jax.Array | np.ndarray, sh_r: NamedSharding) -> jax.Array:
        if isinstance(tokens, jax.Array):
            if tokens.ndim != 1 or tokens.shape[0] <= 0:
                raise ValueError(f"Expected non-empty 1D tokens, got shape {tokens.shape}")
            if tokens.dtype == jnp.int32 and tokens.sharding == sh_r:
                return tokens
            return jax.device_put(tokens.astype(jnp.int32), sh_r)
        tok_np = np.asarray(tokens, dtype=np.int32)
        if tok_np.ndim != 1 or tok_np.shape[0] <= 0:
            raise ValueError(f"Expected non-empty 1D tokens, got shape {tok_np.shape}")
        return jax.device_put(tok_np, sh_r)

    def _pack_block_caches(
        self, caches_list: list[dict[str, Any]], b_idx: int
    ) -> tuple[list[dict[str, jax.Array]], list[list[dict[str, jax.Array]]]]:
        kv_b = [c["kv"][b_idx] for c in caches_list]
        gdn_b = [[c["gdn"][b_idx][g] for c in caches_list] for g in range(self.cfg.gdn_per_block)]
        return kv_b, gdn_b

    def _unpack_block_gdn(
        self, caches_list: list[dict[str, Any]], new_gdn_all: list[list[dict[str, jax.Array]]]
    ) -> None:
        bsz = len(caches_list)
        g_per = self.cfg.gdn_per_block
        g_cursor = 0
        for b_idx in range(self.cfg.num_superblocks):
            blk_gdns = new_gdn_all[g_cursor : g_cursor + g_per]
            g_cursor += g_per
            for row in range(bsz):
                caches_list[row]["gdn"][b_idx] = [blk_gdns[g][row] for g in range(g_per)]

    def _validate_positions(
        self,
        positions: Sequence[int] | np.ndarray,
        bsz: int,
        *,
        min_pos: int,
        max_pos_exclusive: int,
    ) -> np.ndarray:
        pos_np = np.asarray(positions, dtype=np.int32).reshape(-1)
        if pos_np.shape != (bsz,):
            raise ValueError(f"Expected {bsz} positions, got shape {pos_np.shape}")
        if np.any(pos_np < min_pos) or np.any(pos_np >= max_pos_exclusive):
            raise ValueError(
                f"positions {pos_np.tolist()} out of valid range [{min_pos}, {max_pos_exclusive})"
            )
        return pos_np

    def _validate_chunk_idx(self, chunk_idx: int) -> int:
        idx = int(chunk_idx)
        n_chunks = self.cfg.max_len // self.cfg.snap_chunk
        if not (0 <= idx < n_chunks):
            raise ValueError(f"chunk_idx {idx} out of range [0, {n_chunks})")
        return idx

    # ---- Public Execution API ----

    def prefill_piece(
        self,
        cache: dict[str, Any],
        tokens: jax.Array | np.ndarray,
        pos: int,
        valid_len: int,
        *,
        mode: str = "auto",
    ) -> jax.Array:
        """Prefill one padded token bucket `[T]` into `cache` (in-place update of cache dict).

        Returns sharded `logits_last_local` (`fp32[1, V_local]`) ready for `sample_first_token()`.
        """
        sh_r = NamedSharding(self.mesh, _R)
        tok_arr = self._place_tokens_1d(tokens, sh_r)
        t_len = int(tok_arr.shape[0])
        pos_i = int(pos)
        val_i = int(valid_len)
        if not (0 <= val_i <= t_len):
            raise ValueError(f"valid_len {val_i} out of range [0, {t_len}]")
        if pos_i < 0 or pos_i + val_i > self.cfg.max_len:
            raise ValueError(f"prefill slice [pos={pos_i}, pos+valid_len={pos_i + val_i}] exceeds max_len={self.cfg.max_len}")

        pos_arr = jax.device_put(np.int32(pos_i), sh_r)
        val_arr = jax.device_put(np.int32(val_i), sh_r)

        emb_prog = self._get_prog(("prefill_embed", t_len), lambda: self._build_embed(f"prefill_embed_t{t_len}"))
        blk_prog = self._get_prog(("prefill_block", mode, t_len), lambda: self._build_prefill_block(mode, t_len))
        head_prog = self._get_prog(
            ("prefill_head", self.has_mtp, t_len), lambda: self._build_prefill_head(self.has_mtp, t_len)
        )

        x = emb_prog(tok_arr, self.params["embed"])
        for b_idx in range(self.cfg.num_superblocks):
            x, new_kv, new_gdn = blk_prog(
                x, self.params["blocks"][b_idx], cache["kv"][b_idx], cache["gdn"][b_idx], pos_arr, val_arr
            )
            cache["kv"][b_idx] = new_kv
            cache["gdn"][b_idx] = new_gdn

        if self.has_mtp:
            logits_last, new_mkv, new_hc = head_prog(
                tok_arr,
                x,
                cache["h_carry"],
                cache["mtp_kv"],
                self.params["embed"],
                self.params["norm"],
                self.params["lm_head"],
                self.params["mtp"],
                pos_arr,
                val_arr,
            )
            cache["mtp_kv"] = new_mkv
            cache["h_carry"] = new_hc
            return logits_last

        return head_prog(x, self.params["norm"], self.params["lm_head"], val_arr)

    def sample_first_token(self, logits_last_local: jax.Array, sampler: DeviceSampler) -> int:
        """Sample token #1 strictly on-chip via DeviceSampler (zero full-vocab host transfer)."""
        temp, top_p, top_k, key = sampler.bind_rows(self.mesh, 1)
        prog = self._get_prog(("sample_logits",), self._build_sample_logits)
        toks, next_key = prog(logits_last_local, temp, top_p, top_k, key)
        sampler.advance(next_key)
        return int(np.asarray(toks)[0])

    def decode_rows(
        self,
        caches_list: list[dict[str, Any]],
        tokens: Sequence[int] | np.ndarray,
        positions: Sequence[int] | np.ndarray,
        sampler: DeviceSampler,
        *,
        on_dispatched: Callable[[], None] | None = None,
    ) -> np.ndarray:
        """Run one batched plain decode step `[B, 1]` with automatic MTP KV/h_carry sync.

        Note: When `self.has_mtp`, callers must pass `positions[b] >= 1` (warmup uses `[1] * B`).
        Returns `np.ndarray` of shape `(B,)` (`int32`) sampled tokens.
        """
        bsz = _validate_batch_caches(caches_list)
        min_pos = 1 if self.has_mtp else 0
        pos_np = self._validate_positions(positions, bsz, min_pos=min_pos, max_pos_exclusive=self.cfg.max_len)
        tok_np = np.asarray(tokens, dtype=np.int32).reshape(-1)
        if tok_np.shape != (bsz,):
            raise ValueError(f"Expected {bsz} tokens, got shape {tok_np.shape}")
        temp, top_p, top_k, key = sampler.bind_rows(self.mesh, bsz)

        sh_r = NamedSharding(self.mesh, _R)
        tok_arr_2d = jax.device_put(tok_np.reshape(bsz, 1), sh_r)
        pos_arr = jax.device_put(pos_np, sh_r)
        val_arr = jax.device_put(np.ones((bsz,), dtype=np.int32), sh_r)

        emb_prog = self._get_prog(("decode_embed_rows", bsz), lambda: self._build_embed(f"decode_embed_rows_b{bsz}"))
        blk_prog = self._get_prog(("decode_block_rows", bsz), lambda: self._build_decode_block_rows(bsz))
        head_prog = self._get_prog(
            ("decode_head_rows", bsz, self.has_mtp), lambda: self._build_decode_head_rows(bsz, self.has_mtp)
        )

        x = emb_prog(tok_arr_2d, self.params["embed"])  # [B, 1, D]
        for b_idx in range(self.cfg.num_superblocks):
            kv_b, gdn_b = self._pack_block_caches(caches_list, b_idx)
            x, new_kvs, new_gdns = blk_prog(x, self.params["blocks"][b_idx], kv_b, gdn_b, pos_arr, val_arr)
            for row in range(bsz):
                caches_list[row]["kv"][b_idx] = new_kvs[row]
                caches_list[row]["gdn"][b_idx] = [new_gdns[g][row] for g in range(self.cfg.gdn_per_block)]

        if self.has_mtp:
            mkvs = [c["mtp_kv"] for c in caches_list]
            hcs = [c["h_carry"] for c in caches_list]
            next_toks, new_mkvs, new_hcs, next_key = head_prog(
                tok_arr_2d,
                x,
                mkvs,
                hcs,
                self.params["embed"],
                self.params["norm"],
                self.params["lm_head"],
                self.params["mtp"],
                pos_arr,
                temp,
                top_p,
                top_k,
                key,
            )
            for row in range(bsz):
                caches_list[row]["mtp_kv"] = new_mkvs[row]
                caches_list[row]["h_carry"] = new_hcs[row]
        else:
            next_toks, next_key = head_prog(
                x, self.params["norm"], self.params["lm_head"], temp, top_p, top_k, key
            )

        sampler.advance(next_key)
        if on_dispatched is not None:
            on_dispatched()
        return np.asarray(next_toks, dtype=np.int32)

    def mtp_start_rows(
        self,
        caches_list: list[dict[str, Any]],
        anchor_tokens: Sequence[int] | np.ndarray,
        positions: Sequence[int] | np.ndarray,
        sampler: DeviceSampler,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Bootstrap MTP drafts `(drafts [B,3], cand [B,3,K_d], q [B,3,K_d])` for B sequences."""
        if not self.has_mtp:
            raise RuntimeError("MTP is disabled or mtp weights are not loaded")
        bsz = _validate_batch_caches(caches_list)
        pos_np = self._validate_positions(positions, bsz, min_pos=1, max_pos_exclusive=self.cfg.max_len)
        anc_np = np.asarray(anchor_tokens, dtype=np.int32).reshape(-1)
        if anc_np.shape != (bsz,):
            raise ValueError(f"Expected {bsz} anchor_tokens, got shape {anc_np.shape}")
        temp, top_p, top_k, key = sampler.bind_rows(self.mesh, bsz)

        sh_r = NamedSharding(self.mesh, _R)
        anc_arr = jax.device_put(anc_np, sh_r)
        pos_arr = jax.device_put(pos_np, sh_r)

        prog = self._get_prog(("mtp_start_rows", bsz), lambda: self._build_mtp_start_rows(bsz))
        mkvs = [c["mtp_kv"] for c in caches_list]
        hcs = [c["h_carry"] for c in caches_list]
        drafts, cand, q, new_mkvs, next_key = prog(
            anc_arr,
            mkvs,
            hcs,
            self.params["embed"],
            self.params["lm_head"],
            self.params["mtp"],
            pos_arr,
            temp,
            top_p,
            top_k,
            key,
        )
        for row in range(bsz):
            caches_list[row]["mtp_kv"] = new_mkvs[row]
        sampler.advance(next_key)
        return drafts, cand, q

    def mtp_start(
        self,
        cache: dict[str, Any],
        anchor_token: int,
        pos: int,
        sampler: DeviceSampler,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Single-sequence (B=1) wrapper around `mtp_start_rows`."""
        return self.mtp_start_rows([cache], [anchor_token], [pos], sampler)

    def mtp_step_rows(
        self,
        caches_list: list[dict[str, Any]],
        anchor_tokens: Sequence[int] | np.ndarray,
        drafts: jax.Array,
        cand: jax.Array,
        q: jax.Array,
        positions: Sequence[int] | np.ndarray,
        sampler: DeviceSampler,
        *,
        stop_ids: Sequence[int] = (),
        on_dispatched: Callable[[], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, jax.Array, jax.Array, jax.Array]:
        """Run one complete 3-phase MTP speculative cycle for B heterogeneous sequences.

        Returns:
            (accepted_counts int32[B] in {0..3}, bonus_tokens int32[B],
             next_drafts int32[B, 3], next_cand int32[B, 3, K_d], next_q fp32[B, 3, K_d]).
        """
        if not self.has_mtp:
            raise RuntimeError("MTP is disabled or mtp weights are not loaded")

        # Validate ALL inputs BEFORE Phase 1 donates/mutates any KV cache
        bsz = _validate_batch_caches(caches_list)
        pos_np = self._validate_positions(positions, bsz, min_pos=1, max_pos_exclusive=self.cfg.max_len - 3)
        anc_np = np.asarray(anchor_tokens, dtype=np.int32).reshape(-1)
        if anc_np.shape != (bsz,):
            raise ValueError(f"Expected {bsz} anchor_tokens, got shape {anc_np.shape}")
        if drafts.shape != (bsz, 3):
            raise ValueError(f"Expected drafts shape {(bsz, 3)}, got {drafts.shape}")
        if cand.ndim != 3 or cand.shape[:2] != (bsz, 3) or q.shape != cand.shape:
            raise ValueError(f"Expected cand/q shape (B={bsz}, 3, K_d), got cand={cand.shape}, q={q.shape}")
        stop_np = pack_stop_ids(stop_ids)
        temp, top_p, top_k, key = sampler.bind_rows(self.mesh, bsz)

        sh_r = NamedSharding(self.mesh, _R)
        anc_arr = jax.device_put(anc_np, sh_r)
        pos_arr = jax.device_put(pos_np, sh_r)
        val_4 = jax.device_put(np.full((bsz,), 4, dtype=np.int32), sh_r)
        stop_arr = jax.device_put(stop_np, sh_r)

        emb_prog = self._get_prog(("verify_embed_rows", bsz), lambda: self._build_verify_embed_rows(bsz))
        ver_blk = self._get_prog(("verify_block_rows", bsz), lambda: self._build_verify_block_rows(bsz))
        ver_head = self._get_prog(("verify_head_rows", bsz), lambda: self._build_verify_head_rows(bsz))
        acc_prog = self._get_prog(("spec_accept_replay", bsz), lambda: self._build_spec_accept_and_replay(bsz))
        prop_prog = self._get_prog(("mtp_propose_rows", bsz), lambda: self._build_mtp_propose_rows(bsz))

        # --- Phase 1: 16 x verify_block_rows (kv donated, gdn NOT donated) ---
        x = emb_prog(anc_arr, drafts, self.params["embed"])  # [B, 4, D]
        kins_all: list[list[dict[str, jax.Array]]] = []
        gdn_states_all: list[list[dict[str, jax.Array]]] = []
        for b_idx in range(self.cfg.num_superblocks):
            kv_b, gdn_b = self._pack_block_caches(caches_list, b_idx)
            x, new_kvs, kins_blk = ver_blk(x, self.params["blocks"][b_idx], kv_b, gdn_b, pos_arr, val_4)
            for row in range(bsz):
                caches_list[row]["kv"][b_idx] = new_kvs[row]
            gdn_states_all.extend(gdn_b)
            kins_all.extend(kins_blk)

        h_backbone, logits_target = ver_head(x, self.params["norm"], self.params["lm_head"])

        # --- Phase 2: 1 x spec_accept_and_replay (donates all 48 GDN states in 1 dispatch) ---
        a, bonus, new_gdn_all, k_d0, k_d1, k_d2, next_key = acc_prog(
            logits_target, drafts, cand, q, gdn_states_all, kins_all, temp, top_p, top_k, stop_arr, key
        )
        self._unpack_block_gdn(caches_list, new_gdn_all)

        # --- Phase 3: 1 x mtp_propose_rows (donates mtp_kvs, updates h_carry[b] = h_backbone[b, a[b]]) ---
        mkvs = [c["mtp_kv"] for c in caches_list]
        next_drafts, next_cand, next_q, new_mkvs, new_hcs = prop_prog(
            drafts,
            bonus,
            a,
            h_backbone,
            mkvs,
            self.params["embed"],
            self.params["lm_head"],
            self.params["mtp"],
            pos_arr,
            temp,
            top_p,
            top_k,
            k_d0,
            k_d1,
            k_d2,
        )
        for row in range(bsz):
            caches_list[row]["mtp_kv"] = new_mkvs[row]
            caches_list[row]["h_carry"] = new_hcs[row]

        sampler.advance(next_key)
        if on_dispatched is not None:
            on_dispatched()
        a_np, bonus_np = jax.device_get((a, bonus))
        return np.asarray(a_np, dtype=np.int32), np.asarray(bonus_np, dtype=np.int32), next_drafts, next_cand, next_q

    def mtp_step(
        self,
        cache: dict[str, Any],
        anchor_token: int,
        drafts: jax.Array,
        cand: jax.Array,
        q: jax.Array,
        pos: int,
        sampler: DeviceSampler,
        *,
        stop_ids: Sequence[int] = (),
    ) -> tuple[int, int, jax.Array, jax.Array, jax.Array]:
        """Single-sequence (B=1) wrapper around `mtp_step_rows`."""
        a, bonus, nd, nc, nq = self.mtp_step_rows(
            [cache], [anchor_token], drafts, cand, q, [pos], sampler, stop_ids=stop_ids
        )
        return int(a[0]), int(bonus[0]), nd, nc, nq

    def snapshot_chunk(self, cache: dict[str, Any], chunk_idx: int) -> list[dict[str, jax.Array]]:
        """Extract one fixed `snap_chunk` slice from all KV layers (backbone + MTP) WITHOUT donation."""
        idx = self._validate_chunk_idx(chunk_idx)
        kv_layers = list(cache["kv"]) + ([cache["mtp_kv"]] if self.has_mtp else [])
        prog = self._get_prog(("snapshot_chunk", len(kv_layers)), lambda: self._build_snapshot_chunk(len(kv_layers)))
        idx_arr = jax.device_put(np.int32(idx), NamedSharding(self.mesh, _R))
        return prog(kv_layers, idx_arr)

    def restore_chunk(
        self,
        cache: dict[str, Any],
        chunk_slices: list[dict[str, jax.Array]],
        chunk_idx: int,
    ) -> None:
        """Restore one fixed `snap_chunk` slice into all KV layers (backbone + MTP) WITH donation."""
        idx = self._validate_chunk_idx(chunk_idx)
        kv_layers = list(cache["kv"]) + ([cache["mtp_kv"]] if self.has_mtp else [])
        if len(chunk_slices) != len(kv_layers):
            raise ValueError(f"Expected {len(kv_layers)} chunk_slices, got {len(chunk_slices)}")
        prog = self._get_prog(("restore_chunk", len(kv_layers)), lambda: self._build_restore_chunk(len(kv_layers)))
        idx_arr = jax.device_put(np.int32(idx), NamedSharding(self.mesh, _R))
        updated = prog(kv_layers, chunk_slices, idx_arr)
        n_bb = self.cfg.num_superblocks
        cache["kv"] = updated[:n_bb]
        if self.has_mtp:
            cache["mtp_kv"] = updated[n_bb]

    def warmup(
        self,
        *,
        batch_sizes: Sequence[int] = (1,),
        prefill_buckets: Sequence[int] = (64,),
        with_mtp: bool = True,
        with_snapstore: bool = True,
    ) -> None:
        """Pre-compile AOT/JIT programs safely with lazy cache allocation (uses pos=[1]*B for decode_rows!)."""
        sorted_sizes = sorted({int(b) for b in batch_sizes if int(b) >= 1})
        need_any = bool(prefill_buckets or with_snapstore or sorted_sizes)
        if not need_any:
            return
        # Allocate only 1 cache during peak-memory prefill & SnapStore warmup, then grow lazily per B.
        caches: list[dict[str, Any]] = [self.alloc_cache()]
        sampler = DeviceSampler(temperature=0.0, top_p=1.0, top_k=0, seed=0)
        try:
            for t_len in prefill_buckets:
                toks = np.zeros((t_len,), dtype=np.int32)
                logits_last = self.prefill_piece(caches[0], toks, pos=0, valid_len=min(t_len, 2))
                try:
                    _ = self.sample_first_token(logits_last, sampler)
                finally:
                    delete_cache(logits_last)

            if with_snapstore:
                sl = self.snapshot_chunk(caches[0], 0)
                try:
                    self.restore_chunk(caches[0], sl, 0)
                    jax.block_until_ready(caches[0]["kv"])
                finally:
                    delete_cache(sl)
                    del sl

            for bsz in sorted_sizes:
                while len(caches) < bsz:
                    caches.append(self.alloc_cache())
                sub = caches[:bsz]
                # CRITICAL (Spec §4.4.3): decode_rows warmup MUST use pos=[1]*B (never [0]*B) for MTP sync!
                _ = self.decode_rows(sub, [0] * bsz, [1] * bsz, sampler)
                if self.has_mtp and with_mtp:
                    dr, ca, q_p = self.mtp_start_rows(sub, [0] * bsz, [1] * bsz, sampler)
                    nd = nc = nq = None
                    try:
                        _, _, nd, nc, nq = self.mtp_step_rows(sub, [0] * bsz, dr, ca, q_p, [1] * bsz, sampler)
                        jax.block_until_ready(nd)
                    finally:
                        delete_cache((dr, ca, q_p, nd, nc, nq))
        finally:
            for c in caches:
                delete_cache(c)


__all__ = [
    "DeviceSampler",
    "MAX_STOP_IDS",
    "Qwen38Engine",
    "all_gather_tp",
    "alloc_empty_cache",
    "cache_specs",
    "chip_rank",
    "chunked_top_k",
    "delete_cache",
    "device_probs",
    "device_sample",
    "embed_lookup",
    "gdn_layer_spec",
    "kin_layer_spec",
    "kv_layer_spec",
    "make_mesh",
    "pack_stop_ids",
    "param_specs",
    "spec_accept",
    "tp_psum",
]
