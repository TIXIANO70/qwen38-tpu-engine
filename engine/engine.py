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

JitWrapper = Callable[[Callable[..., Any], str, tuple[int, ...]], Callable[..., Any]]


def _default_jit(fn: Callable[..., Any], _name: str, donate_argnums: tuple[int, ...] = ()) -> Callable[..., Any]:
    return jax.jit(fn, donate_argnums=donate_argnums)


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


def _alloc_kv_on_device(cfg: Cfg, mesh: Mesh, dtype: jnp.dtype) -> dict[str, jax.Array]:
    sp = kv_layer_spec(cfg)
    out_sh = jax.tree_util.tree_map(lambda p: NamedSharding(mesh, p), sp)

    if cfg.kv_dtype == "int8":
        def _make():
            return {
                "kv": jnp.zeros((cfg.num_key_value_heads, cfg.max_len, cfg.head_dim // 2), dtype=jnp.int32),
                "ks": jnp.zeros((cfg.num_key_value_heads * cfg.max_len,), dtype=jnp.float32),
                "vs": jnp.zeros((cfg.num_key_value_heads * cfg.max_len,), dtype=jnp.float32),
            }
    else:
        def _make():
            return {
                "k": jnp.zeros((cfg.num_key_value_heads, cfg.max_len, cfg.head_dim), dtype=dtype),
                "v": jnp.zeros((cfg.num_key_value_heads, cfg.max_len, cfg.head_dim), dtype=dtype),
            }

    return jax.jit(_make, out_shardings=out_sh)()


def _alloc_gdn_on_device(cfg: Cfg, mesh: Mesh, conv_dtype: jnp.dtype) -> dict[str, jax.Array]:
    sp = gdn_layer_spec()
    out_sh = jax.tree_util.tree_map(lambda p: NamedSharding(mesh, p), sp)

    def _make():
        return {
            "conv": jnp.zeros((cfg.linear_conv_kernel_dim - 1, cfg.gdn_qkv_dim), dtype=conv_dtype),
            "rec": jnp.zeros(
                (cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim),
                dtype=jnp.float32,
            ),
        }

    return jax.jit(_make, out_shardings=out_sh)()


def alloc_empty_cache(
    cfg: Cfg,
    mesh: Mesh,
    *,
    has_mtp: bool | None = None,
    dtype: jnp.dtype = jnp.bfloat16,
) -> dict[str, Any]:
    """Allocate an empty sharded cache set directly in device HBM (zero host staging peak)."""
    if has_mtp is None:
        has_mtp = cfg.num_nextn_predict_layers > 0
    cfg.validate_for_mesh(int(mesh.shape["kv"]), int(mesh.shape["rep"]))

    kv_list = [_alloc_kv_on_device(cfg, mesh, dtype) for _ in range(cfg.num_superblocks)]
    gdn_list = [
        [_alloc_gdn_on_device(cfg, mesh, dtype) for _ in range(cfg.gdn_per_block)]
        for _ in range(cfg.num_superblocks)
    ]
    mtp_kv = _alloc_kv_on_device(cfg, mesh, dtype) if has_mtp else None
    h_carry = (
        jax.jit(lambda: jnp.zeros((1, cfg.hidden_size), dtype=dtype), out_shardings=NamedSharding(mesh, _R))()
        if has_mtp
        else None
    )
    return {
        "kv": kv_list,
        "gdn": gdn_list,
        "mtp_kv": mtp_kv,
        "h_carry": h_carry,
    }


def delete_cache(cache: dict[str, Any]) -> None:
    """Explicitly release all live JAX device buffers held by a sequence cache."""
    for leaf in jax.tree_util.tree_leaves(cache):
        if isinstance(leaf, jax.Array) and not leaf.is_deleted():
            leaf.delete()


# ---------------------------------------------------------------------------
# On-chip sampling: exact chunked_top_k, dynamic top_k + top_p, spec_accept
# ---------------------------------------------------------------------------


def chunked_top_k(z: jax.Array, k: int, *, chunk_size: int = 2048) -> tuple[jax.Array, jax.Array]:
    """Exact top-k along axis -1 of fp32[N, V_local] via chunked lax.top_k + merge scan.

    Avoids sorting 31,040 vocab elements at once on TPU while remaining 100% exact
    (guaranteed identical set and values to full lax.top_k).
    """
    n_rows, v_local = z.shape
    if k <= 0 or k > v_local:
        raise ValueError(f"chunked_top_k requires 1 <= k <= V_local ({v_local}), got k={k}")

    z32 = z.astype(jnp.float32)
    chunk = max(int(chunk_size), 2 * k)
    if v_local <= chunk or k >= v_local:
        vals, idx = lax.top_k(z32, k)
        return vals, idx.astype(jnp.int32)

    pad = (chunk - (v_local % chunk)) % chunk
    z_pad = jnp.pad(z32, ((0, 0), (0, pad)), constant_values=-jnp.inf) if pad > 0 else z32
    n_chunks = (v_local + pad) // chunk
    z_chunks = z_pad.reshape(n_rows, n_chunks, chunk).swapaxes(0, 1)  # [n_chunks, N, chunk]
    chunk_bases = jnp.arange(n_chunks, dtype=jnp.int32) * jnp.int32(chunk)

    init_v = jnp.full((n_rows, k), -jnp.inf, dtype=jnp.float32)
    init_i = jnp.zeros((n_rows, k), dtype=jnp.int32)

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

    (out_v, out_i), _ = lax.scan(_merge, (init_v, init_i), (z_chunks, chunk_bases))
    return out_v, out_i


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

    Applies dynamic `top_k` (32-step bisection + exact `min(vals >= lo)` snapping + tie-break)
    strictly BEFORE softmax and `top_p` (24-step bisection), finishing with
    `keep = keep_k & ((p >= thr_p) | is_argmax)`.
    """
    n_rows, v_local = z_local.shape
    tp = tp_size_local()
    kc = min(max(1, n_cand // tp), v_local)

    vals_l, idx_l = chunked_top_k(z_local.astype(jnp.float32), kc, chunk_size=topk_chunk_size)
    gidx_l = idx_l.astype(jnp.int32) + chip_rank() * jnp.int32(v_local)

    vals = all_gather_tp(vals_l, axis=1)  # fp32[N, C]
    gidx = all_gather_tp(gidx_l, axis=1)  # int32[N, C]
    c_size = vals.shape[1]

    gi = jnp.argmax(vals, axis=1).astype(jnp.int32)  # [N]
    greedy = jnp.take_along_axis(gidx, gi[:, None], axis=1)[:, 0]  # int32[N]
    is_argmax = jnp.arange(c_size, dtype=jnp.int32)[None, :] == gi[:, None]  # bool[N, C]

    temp_2d = jnp.reshape(jnp.asarray(temperature, jnp.float32), (-1, 1))
    top_p_2d = jnp.reshape(jnp.asarray(top_p, jnp.float32), (-1, 1))
    top_k_2d = jnp.reshape(jnp.asarray(top_k, jnp.int32), (-1, 1))

    # --- 1. Dynamic top_k BEFORE softmax / top_p ---
    k_eff = jnp.where(top_k_2d <= jnp.int32(0), jnp.int32(c_size), jnp.minimum(top_k_2d, jnp.int32(c_size)))
    finite_mask = jnp.isfinite(vals)
    hi_raw = jnp.max(jnp.where(finite_mask, vals, -jnp.inf), axis=1, keepdims=True)
    hi0 = jnp.where(jnp.isfinite(hi_raw), hi_raw, 0.0)
    lo_raw = jnp.min(jnp.where(finite_mask, vals, jnp.inf), axis=1, keepdims=True)
    lo0 = jnp.where(jnp.isfinite(lo_raw), lo_raw, hi0 - 1.0)

    lo = lo0
    hi = hi0
    for _ in range(32):
        mid = 0.5 * lo + 0.5 * hi
        cnt = jnp.sum(vals >= mid, axis=1, keepdims=True)
        lo = jnp.where(cnt >= k_eff, mid, lo)
        hi = jnp.where(cnt >= k_eff, hi, mid)

    # Provably exact snapping (even for 1-ULP adjacent floats and bf16 ties):
    # since count(vals >= lo) >= k_eff and hi - lo < 1 ULP, min(vals >= lo) is the exact k_eff-th value.
    thr_k_raw = jnp.min(jnp.where(vals >= lo, vals, jnp.inf), axis=1, keepdims=True)
    thr_k = jnp.where(jnp.isfinite(thr_k_raw), thr_k_raw, hi0)

    strict_above = vals > thr_k
    n_strict = jnp.sum(strict_above, axis=1, keepdims=True)
    ties = vals == thr_k
    tie_rank = jnp.cumsum(ties.astype(jnp.int32), axis=1)
    rem = jnp.maximum(k_eff - n_strict, jnp.int32(0))
    keep_k = strict_above | (ties & (tie_rank <= rem))
    keep_k = jnp.where(k_eff >= jnp.int32(c_size), jnp.ones_like(keep_k), keep_k)
    keep_k = keep_k | is_argmax

    # --- 2. Stable fp32 softmax + 24-step top_p bisection over keep_k ---
    t_safe = jnp.where(temp_2d > 0.0, temp_2d, 1.0)
    scaled = jnp.where(keep_k, vals / t_safe, -jnp.inf)
    max_s = jnp.max(scaled, axis=1, keepdims=True)
    lp0 = scaled - max_s
    p0 = jnp.where(keep_k, jnp.exp(lp0), 0.0)
    p = p0 / jnp.maximum(jnp.sum(p0, axis=1, keepdims=True), 1e-12)

    lo_p = jnp.zeros((n_rows, 1), dtype=jnp.float32)
    hi_p = jnp.max(p, axis=1, keepdims=True)
    for _ in range(24):
        mid_p = 0.5 * lo_p + 0.5 * hi_p
        ok = jnp.sum(jnp.where(p >= mid_p, p, 0.0), axis=1, keepdims=True) >= top_p_2d
        lo_p = jnp.where(ok, mid_p, lo_p)
        hi_p = jnp.where(ok, hi_p, mid_p)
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
    stop_ids: tuple[int, ...] = (),
) -> tuple[jax.Array, jax.Array]:
    """Lossless Leviathan et al. (2023) rejection sampling crossing ONLY at rejection index a[b].

    Peak cross tensor is `[B, C, K_d]` (~512 KB x B for C=2048, K_d=64) instead of `[B, 3, C, K_d]`.
    Returns:
        (a int32[B] in [0, T-1] accepted draft count, bonus int32[B] token emitted after accepted drafts).
    """
    bsz, t_ver, _ = p.shape
    k_d = cand.shape[-1]
    d = drafts.astype(jnp.int32)  # [B, T-1]
    b_idx = jnp.arange(bsz, dtype=jnp.int32)

    p_d = jnp.sum(jnp.where(gidx[:, :-1] == d[..., None], p[:, :-1], 0.0), axis=-1)  # [B, T-1]
    q_d = jnp.sum(jnp.where(cand == d[..., None], q, 0.0), axis=-1)  # [B, T-1]
    u = jax.random.uniform(k_u, (bsz, t_ver - 1), dtype=jnp.float32)
    acc = u * q_d < p_d

    ok = acc
    for sid in stop_ids:
        ok = ok & (d != jnp.int32(sid))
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
        self._placed: tuple[jax.Array, jax.Array, jax.Array] | None = None
        self.set(temperature, top_p, top_k)

    def set(
        self,
        temperature: float | Sequence[float] | np.ndarray,
        top_p: float | Sequence[float] | np.ndarray,
        top_k: int | Sequence[int] | np.ndarray = 0,
    ) -> None:
        """Update sampling controls (scalar or [B] vector); placed on device lazily on next bind()."""
        self.temperature = np.asarray(temperature, dtype=np.float32)
        self.top_p = np.asarray(top_p, dtype=np.float32)
        self.top_k = np.asarray(top_k, dtype=np.int32)
        self._placed = None

    def bind(self, mesh: Mesh) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Return replicated (temperature, top_p, top_k, key) arrays on `mesh`."""
        sh = NamedSharding(mesh, _R)
        if self._mesh is not mesh or self._key is None:
            self._mesh = mesh
            self._key = jax.device_put(jax.random.PRNGKey(self.seed), sh)
            self._placed = None
        if self._placed is None:
            self._placed = (
                jax.device_put(self.temperature, sh),
                jax.device_put(self.top_p, sh),
                jax.device_put(self.top_k, sh),
            )
        return self._placed[0], self._placed[1], self._placed[2], self._key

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

    def alloc_cache(self) -> dict[str, Any]:
        """Allocate a fresh sharded cache set on `self.mesh`."""
        return alloc_empty_cache(self.cfg, self.mesh, has_mtp=self.has_mtp, dtype=self.act_dtype)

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

    def _build_prefill_block(self, mode: str) -> Callable[..., Any]:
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

        return self._jit(_fn, f"prefill_block_{mode}", (2, 3))

    def _build_prefill_head(self, with_mtp: bool) -> Callable[..., Any]:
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

            return self._jit(_fn, "prefill_head", ())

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

        return self._jit(_fn_mtp, "prefill_head_mtp", (3,))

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

        def _fn_mtp(tokens, x, mtp_kvs, h_carries, embed_w, norm_w, lm_w, mtp_p, positions, temperature, top_p, top_k, key):
            def _local(tok_l, x_l, mkvs_l, hcs_l, emb_l, nw_l, lmw_l, mp_l, pos_l, t_l, p_l, k_l, key_l):
                h_norm = rmsnorm_zero(x_l, nw_l, loc.rms_norm_eps)
                h_for_mtp = h_norm if loc.mtp_h_post_norm else x_l
                logits_l = dot_t(h_norm[:, 0, :], lmw_l)
                k_draw, next_key = jax.random.split(key_l)
                next_toks = device_sample(logits_l, t_l, p_l, k_l, k_draw, n_cand=n_cand, topk_chunk_size=chunk_sz)
                # Sync MTP KV cache at slot pos[b] - 1 (no lm_head) and advance h_carry[b] = h_backbone[b]
                new_mkvs, new_hcs = mtp_sync_step_rows(tok_l, hcs_l, h_for_mtp, emb_l, mp_l, mkvs_l, pos_l, loc)
                return next_toks, new_mkvs, new_hcs, next_key

            return self._smap(
                _local,
                (_R, _R, kv_sp, hc_sp, emb_sp, norm_sp, lm_sp, mtp_sp, _R, _R, _R, _R, _R),
                (_R, kv_sp, hc_sp, _R),
            )(tokens, x, mtp_kvs, h_carries, embed_w, norm_w, lm_w, mtp_p, positions, temperature, top_p, top_k, key)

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
        kin_one = {
            "k": P(None, _TP_AXIS, None),
            "v": P(None, _TP_AXIS, None),
            "exp_g": P(None, _TP_AXIS),
            "beta": P(None, _TP_AXIS),
            "conv_hist": P(None, _TP_AXIS),
        }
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

    def _build_spec_accept_and_replay(self, bsz: int, stop_ids: tuple[int, ...]) -> Callable[..., Any]:
        """Phase 2 of MTP: 1 AOT dispatch donating all 48 GDN states across B sequences."""
        n_gdn = self.cfg.num_gdn_layers
        gdn_all_sp = [[gdn_layer_spec() for _ in range(bsz)] for _ in range(n_gdn)]
        kin_one = {
            "k": P(None, _TP_AXIS, None),
            "v": P(None, _TP_AXIS, None),
            "exp_g": P(None, _TP_AXIS),
            "beta": P(None, _TP_AXIS),
            "conv_hist": P(None, _TP_AXIS),
        }
        kins_all_sp = [[kin_one for _ in range(bsz)] for _ in range(n_gdn)]
        loc = self.loc
        n_cand_t = self.n_cand_target
        chunk_sz = self.topk_chunk_size

        def _probs(z_l, t_l, p_l, k_l, n_cand):
            return device_probs(z_l, t_l, p_l, k_l, n_cand=n_cand, topk_chunk_size=chunk_sz)

        def _fn(logits_target, drafts, cand, q, gdn_states_all, kins_all, temperature, top_p, top_k, key):
            def _local(z_l, dr_l, ca_l, q_l, gs_l, kn_l, t_l, p_l, k_l, key_l):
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
                    key_l,
                    loc,
                    probs_fn=_probs,
                    accept_fn=spec_accept,
                    n_cand_target=n_cand_t,
                    stop_ids=stop_ids,
                )

            return self._smap(
                _local,
                (P(None, None, _TP_AXIS), _R, _R, _R, gdn_all_sp, kins_all_sp, _R, _R, _R, _R),
                (_R, _R, gdn_all_sp, _R, _R, _R, _R),
            )(logits_target, drafts, cand, q, gdn_states_all, kins_all, temperature, top_p, top_k, key)

        # Donate gdn_states_all (arg 4) across all 48 GDN layers in 1 dispatch!
        return self._jit(_fn, f"spec_accept_replay_b{bsz}_s{len(stop_ids)}", (4,))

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

        def _probs(z_l, t_l, p_l, k_l, n_cand):
            return device_probs(z_l, t_l, p_l, k_l, n_cand=n_cand, topk_chunk_size=chunk_sz)

        def _fn(
            drafts_prev,
            bonus,
            a,
            h_backbone,
            mtp_kvs,
            h_carries,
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
                dp_l, bn_l, a_l, hb_l, mkvs_l, hcs_l, emb_l, lmw_l, mp_l, pos_l, t_l, p_l, k_l, kd0, kd1, kd2
            ):
                return mtp_propose_rows_local(
                    dp_l,
                    bn_l,
                    a_l,
                    hb_l,
                    hcs_l,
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
                )

            return self._smap(
                _local,
                (_R, _R, _R, _R, kv_sp, hc_sp, emb_sp, lm_sp, mtp_sp, _R, _R, _R, _R, _R, _R, _R),
                (_R, _R, _R, kv_sp, hc_sp),
            )(
                drafts_prev,
                bonus,
                a,
                h_backbone,
                mtp_kvs,
                h_carries,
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
        tok_arr = jax.device_put(np.asarray(tokens, dtype=np.int32), sh_r)
        pos_arr = jax.device_put(np.int32(pos), sh_r)
        val_arr = jax.device_put(np.int32(valid_len), sh_r)

        emb_prog = self._get_prog(("prefill_embed",), lambda: self._build_embed("prefill_embed"))
        blk_prog = self._get_prog(("prefill_block", mode), lambda: self._build_prefill_block(mode))
        head_prog = self._get_prog(("prefill_head", self.has_mtp), lambda: self._build_prefill_head(self.has_mtp))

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
        temp, top_p, top_k, key = sampler.bind(self.mesh)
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
    ) -> np.ndarray:
        """Run one batched plain decode step `[B, 1]` with automatic MTP KV/h_carry sync.

        Note: When `self.has_mtp`, callers must pass `positions[b] >= 1` (warmup uses `[1] * B`).
        Returns `np.ndarray` of shape `(B,)` (`int32`) sampled tokens.
        """
        bsz = len(caches_list)
        sh_r = NamedSharding(self.mesh, _R)
        tok_arr = jax.device_put(np.asarray(tokens, dtype=np.int32).reshape(bsz), sh_r)
        pos_arr = jax.device_put(np.asarray(positions, dtype=np.int32).reshape(bsz), sh_r)
        val_arr = jax.device_put(np.ones((bsz,), dtype=np.int32), sh_r)
        temp, top_p, top_k, key = sampler.bind(self.mesh)

        emb_prog = self._get_prog(("decode_embed_rows", bsz), lambda: self._build_embed(f"decode_embed_rows_b{bsz}"))
        blk_prog = self._get_prog(("decode_block_rows", bsz), lambda: self._build_decode_block_rows(bsz))
        head_prog = self._get_prog(
            ("decode_head_rows", bsz, self.has_mtp), lambda: self._build_decode_head_rows(bsz, self.has_mtp)
        )

        x = emb_prog(tok_arr[:, None], self.params["embed"])  # [B, 1, D]
        for b_idx in range(self.cfg.num_superblocks):
            kv_b = [c["kv"][b_idx] for c in caches_list]
            gdn_b = [[c["gdn"][b_idx][g] for c in caches_list] for g in range(self.cfg.gdn_per_block)]
            x, new_kvs, new_gdns = blk_prog(x, self.params["blocks"][b_idx], kv_b, gdn_b, pos_arr, val_arr)
            for row in range(bsz):
                caches_list[row]["kv"][b_idx] = new_kvs[row]
                caches_list[row]["gdn"][b_idx] = [new_gdns[g][row] for g in range(self.cfg.gdn_per_block)]

        if self.has_mtp:
            mkvs = [c["mtp_kv"] for c in caches_list]
            hcs = [c["h_carry"] for c in caches_list]
            next_toks, new_mkvs, new_hcs, next_key = head_prog(
                tok_arr,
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
        bsz = len(caches_list)
        sh_r = NamedSharding(self.mesh, _R)
        anc_arr = jax.device_put(np.asarray(anchor_tokens, dtype=np.int32).reshape(bsz), sh_r)
        pos_arr = jax.device_put(np.asarray(positions, dtype=np.int32).reshape(bsz), sh_r)
        temp, top_p, top_k, key = sampler.bind(self.mesh)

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
        stop_ids: tuple[int, ...] = (),
    ) -> tuple[np.ndarray, np.ndarray, jax.Array, jax.Array, jax.Array]:
        """Run one complete 3-phase MTP speculative cycle for B heterogeneous sequences.

        Returns:
            (accepted_counts int32[B] in {0..3}, bonus_tokens int32[B],
             next_drafts int32[B, 3], next_cand int32[B, 3, K_d], next_q fp32[B, 3, K_d]).
        """
        if not self.has_mtp:
            raise RuntimeError("MTP is disabled or mtp weights are not loaded")
        bsz = len(caches_list)
        sh_r = NamedSharding(self.mesh, _R)
        anc_arr = jax.device_put(np.asarray(anchor_tokens, dtype=np.int32).reshape(bsz), sh_r)
        pos_arr = jax.device_put(np.asarray(positions, dtype=np.int32).reshape(bsz), sh_r)
        val_4 = jax.device_put(np.full((bsz,), 4, dtype=np.int32), sh_r)
        toks_4 = jnp.concatenate([anc_arr[:, None], drafts.astype(jnp.int32)], axis=1)  # [B, 4]
        temp, top_p, top_k, key = sampler.bind(self.mesh)
        stop_tuple = tuple(int(s) for s in stop_ids)

        emb_prog = self._get_prog(("verify_embed_rows", bsz), lambda: self._build_embed(f"verify_embed_rows_b{bsz}"))
        ver_blk = self._get_prog(("verify_block_rows", bsz), lambda: self._build_verify_block_rows(bsz))
        ver_head = self._get_prog(("verify_head_rows", bsz), lambda: self._build_verify_head_rows(bsz))
        acc_prog = self._get_prog(
            ("spec_accept_replay", bsz, stop_tuple), lambda: self._build_spec_accept_and_replay(bsz, stop_tuple)
        )
        prop_prog = self._get_prog(("mtp_propose_rows", bsz), lambda: self._build_mtp_propose_rows(bsz))

        # --- Phase 1: 16 x verify_block_rows (kv donated, gdn NOT donated) ---
        x = emb_prog(toks_4, self.params["embed"])  # [B, 4, D]
        kins_all: list[list[dict[str, jax.Array]]] = []
        gdn_states_all: list[list[dict[str, jax.Array]]] = []
        for b_idx in range(self.cfg.num_superblocks):
            kv_b = [c["kv"][b_idx] for c in caches_list]
            gdn_b = [[c["gdn"][b_idx][g] for c in caches_list] for g in range(self.cfg.gdn_per_block)]
            x, new_kvs, kins_blk = ver_blk(x, self.params["blocks"][b_idx], kv_b, gdn_b, pos_arr, val_4)
            for row in range(bsz):
                caches_list[row]["kv"][b_idx] = new_kvs[row]
            gdn_states_all.extend(gdn_b)
            kins_all.extend(kins_blk)

        h_backbone, logits_target = ver_head(x, self.params["norm"], self.params["lm_head"])

        # --- Phase 2: 1 x spec_accept_and_replay (donates all 48 GDN states in 1 dispatch) ---
        a, bonus, new_gdn_all, k_d0, k_d1, k_d2, next_key = acc_prog(
            logits_target, drafts, cand, q, gdn_states_all, kins_all, temp, top_p, top_k, key
        )
        g_cursor = 0
        for b_idx in range(self.cfg.num_superblocks):
            blk_gdns = new_gdn_all[g_cursor : g_cursor + self.cfg.gdn_per_block]
            g_cursor += self.cfg.gdn_per_block
            for row in range(bsz):
                caches_list[row]["gdn"][b_idx] = [blk_gdns[g][row] for g in range(self.cfg.gdn_per_block)]

        # --- Phase 3: 1 x mtp_propose_rows (donates mtp_kvs, updates h_carry[b] = h_backbone[b, a[b]]) ---
        mkvs = [c["mtp_kv"] for c in caches_list]
        hcs = [c["h_carry"] for c in caches_list]
        next_drafts, next_cand, next_q, new_mkvs, new_hcs = prop_prog(
            drafts,
            bonus,
            a,
            h_backbone,
            mkvs,
            hcs,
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
        return np.asarray(a, dtype=np.int32), np.asarray(bonus, dtype=np.int32), next_drafts, next_cand, next_q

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
        stop_ids: tuple[int, ...] = (),
    ) -> tuple[int, int, jax.Array, jax.Array, jax.Array]:
        """Single-sequence (B=1) wrapper around `mtp_step_rows`."""
        a, bonus, nd, nc, nq = self.mtp_step_rows(
            [cache], [anchor_token], drafts, cand, q, [pos], sampler, stop_ids=stop_ids
        )
        return int(a[0]), int(bonus[0]), nd, nc, nq

    def snapshot_chunk(self, cache: dict[str, Any], chunk_idx: int) -> list[dict[str, jax.Array]]:
        """Extract one fixed `snap_chunk` slice from all KV layers (backbone + MTP) WITHOUT donation."""
        kv_layers = list(cache["kv"]) + ([cache["mtp_kv"]] if self.has_mtp else [])
        prog = self._get_prog(("snapshot_chunk", len(kv_layers)), lambda: self._build_snapshot_chunk(len(kv_layers)))
        idx_arr = jax.device_put(np.int32(chunk_idx), NamedSharding(self.mesh, _R))
        return prog(kv_layers, idx_arr)

    def restore_chunk(
        self,
        cache: dict[str, Any],
        chunk_slices: list[dict[str, jax.Array]],
        chunk_idx: int,
    ) -> None:
        """Restore one fixed `snap_chunk` slice into all KV layers (backbone + MTP) WITH donation."""
        kv_layers = list(cache["kv"]) + ([cache["mtp_kv"]] if self.has_mtp else [])
        prog = self._get_prog(("restore_chunk", len(kv_layers)), lambda: self._build_restore_chunk(len(kv_layers)))
        idx_arr = jax.device_put(np.int32(chunk_idx), NamedSharding(self.mesh, _R))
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
        """Pre-compile all required AOT/JIT programs safely (uses pos=[1]*B for decode_rows!)."""
        max_b = max(batch_sizes)
        caches = [self.alloc_cache() for _ in range(max_b)]
        sampler = DeviceSampler(temperature=0.0, top_p=1.0, top_k=0, seed=0)
        try:
            for t_len in prefill_buckets:
                toks = np.zeros((t_len,), dtype=np.int32)
                logits_last = self.prefill_piece(caches[0], toks, pos=0, valid_len=min(t_len, 2))
                _ = self.sample_first_token(logits_last, sampler)

            if with_snapstore:
                sl = self.snapshot_chunk(caches[0], 0)
                self.restore_chunk(caches[0], sl, 0)
                jax.block_until_ready(caches[0]["kv"])

            for bsz in batch_sizes:
                sub = caches[:bsz]
                sampler.set(np.zeros(bsz, np.float32), np.ones(bsz, np.float32), np.zeros(bsz, np.int32))
                # CRITICAL (Spec §4.4.3): decode_rows warmup MUST use pos=[1]*B (never [0]*B) for MTP sync!
                _ = self.decode_rows(sub, [0] * bsz, [1] * bsz, sampler)
                if self.has_mtp and with_mtp:
                    dr, ca, q_p = self.mtp_start_rows(sub, [0] * bsz, [1] * bsz, sampler)
                    _ = self.mtp_step_rows(sub, [0] * bsz, dr, ca, q_p, [1] * bsz, sampler)
        finally:
            for c in caches:
                delete_cache(c)


__all__ = [
    "DeviceSampler",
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
    "kv_layer_spec",
    "make_mesh",
    "param_specs",
    "spec_accept",
    "tp_psum",
]
