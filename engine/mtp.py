"""Native Multi-Token Prediction (MTP, k=3) and 2D ("kv", "rep") SPMD primitives.

Implements all shard_map-local MTP operations with zero circular dependencies on engine.py:
- Portable 2D mesh primitives: `chip_rank`, `all_gather_tp`, `tp_psum`, `embed_lookup` (OOB-safe).
- Physical slot invariant: slot `i` always stores `(t_{i+1}, h_i)` (0 gaps for all L >= 1),
  with RoPE position `i + loc.mtp_rope_offset`.
- Streaming prefill (`mtp_prefill_chunk`) dragging only `h_carry [1, D]` across chunks.
- Plain decode synchronization (`mtp_sync_step_rows`) updating `mtp_kv` at `pos - 1` and `h_carry`.
- Bootstrap (`mtp_start_rows_local`) and 3-phase AOT helpers (`spec_accept_and_replay_local`
  donating all 48 GDN states in 1 TPU dispatch, and `mtp_propose_rows_local` fusing Phase E + d=0
  with d=1, d=2 and explicitly updating `h_carry[b] = h_backbone[b, a[b]]`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from engine.config import LocalCfg
from engine.model import (
    conv_replay,
    dot_t,
    full_decoder_layer,
    full_gated_attention_rows,
    gdn_replay,
    mlp_swiglu,
    rmsnorm_zero,
)
from engine.quant8 import linear

# ---------------------------------------------------------------------------
# Portable 2D ("kv", "rep") SPMD primitives (inside shard_map)
# ---------------------------------------------------------------------------


def chip_rank() -> jax.Array:
    """Portable linear chip index r in [0, TP - 1] in row-major ('kv', 'rep') order."""
    return lax.axis_index("kv").astype(jnp.int32) * jnp.int32(lax.axis_size("rep")) + lax.axis_index("rep").astype(
        jnp.int32
    )


def tp_size_local() -> int:
    """Total tensor-parallel world size across ('kv', 'rep')."""
    return int(lax.axis_size("kv") * lax.axis_size("rep"))


def tp_psum(x: jax.Array) -> jax.Array:
    """Sum-reduce across the full 2D ('kv', 'rep') mesh."""
    return lax.psum(x, ("kv", "rep"))


def all_gather_tp(x: jax.Array, axis: int) -> jax.Array:
    """Deterministic row-major all_gather across ('kv', 'rep'): 'rep' first, then 'kv'."""
    x = lax.all_gather(x, "rep", axis=axis, tiled=True)
    return lax.all_gather(x, "kv", axis=axis, tiled=True)


def embed_lookup(tokens: jax.Array, embed_local: jax.Array) -> jax.Array:
    """Vocab-sharded embedding lookup immune to OOB HBM DMA reads on TPU.

    Clips `tokens - lo` strictly into `[0, V_local - 1]` prior to `mode="promise_in_bounds"`,
    zeros out non-owning chips, and reduces across ('kv', 'rep').
    """
    v_local = embed_local.shape[0]
    lo = chip_rank() * jnp.int32(v_local)
    toks = tokens.astype(jnp.int32)
    in_range = (toks >= lo) & (toks < lo + jnp.int32(v_local))
    local_idx = jnp.clip(toks - lo, jnp.int32(0), jnp.int32(v_local - 1))
    gathered = embed_local.at[local_idx].get(mode="promise_in_bounds")
    out_local = jnp.where(in_range[..., None], gathered, jnp.zeros((), embed_local.dtype))
    return lax.psum(out_local, ("kv", "rep"))


# ---------------------------------------------------------------------------
# MTP layer projection & forward (single sequence and batched rows)
# ---------------------------------------------------------------------------


def _mtp_fuse_inputs(
    tokens: jax.Array,
    h_prev: jax.Array,
    embed_local: jax.Array,
    mtp_params: dict[str, Any],
    loc: LocalCfg,
) -> jax.Array:
    """Embed tokens, normalize (embed, h_prev), concat [..., 2*D], column-parallel fc + all_gather."""
    e = embed_lookup(tokens, embed_local)
    e_norm = rmsnorm_zero(e, mtp_params["pre_fc_norm_embedding"], loc.rms_norm_eps)
    h_norm = rmsnorm_zero(h_prev.astype(e.dtype), mtp_params["pre_fc_norm_hidden"], loc.rms_norm_eps)
    eh = jnp.concatenate([e_norm, h_norm], axis=-1)
    proj_local = linear(eh, mtp_params["fc"])  # [..., D / TP]
    return all_gather_tp(proj_local, axis=-1)  # [..., D]


def mtp_layer_forward(
    tokens: jax.Array,
    h_prev: jax.Array,
    embed_local: jax.Array,
    mtp_params: dict[str, Any],
    mtp_kv: dict[str, jax.Array],
    pos: jax.Array | int,
    valid_len: jax.Array | int,
    loc: LocalCfg,
    *,
    use_dynamic_slice: bool = False,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """Single-sequence [T] MTP transformer layer forward.

    Returns:
        (h_for_lm_head [T, D], h_for_recur [T, D], updated mtp_kv).
    """
    x = _mtp_fuse_inputs(tokens, h_prev, embed_local, mtp_params, loc)
    h_out, new_kv = full_decoder_layer(
        x,
        mtp_params["layer"],
        mtp_kv,
        pos,
        valid_len,
        loc,
        tp_reduce=tp_psum,
        rope_offset=loc.mtp_rope_offset,
        use_dynamic_slice=use_dynamic_slice,
    )
    h_normed = rmsnorm_zero(h_out, mtp_params["norm"], loc.rms_norm_eps)
    h_recur = h_normed if loc.mtp_recur_post_norm else h_out
    return h_normed, h_recur, new_kv


def mtp_layer_forward_rows(
    tokens: jax.Array,
    h_prev: jax.Array,
    embed_local: jax.Array,
    mtp_params: dict[str, Any],
    mtp_kvs: list[dict[str, jax.Array]],
    positions: jax.Array,
    valid_lens: jax.Array,
    loc: LocalCfg,
    *,
    use_dynamic_slice: bool = True,
) -> tuple[jax.Array, jax.Array, list[dict[str, jax.Array]]]:
    """Batched [B, T] MTP transformer layer forward (1 batched GEMM + per-row KV/while_loop)."""
    x = _mtp_fuse_inputs(tokens, h_prev, embed_local, mtp_params, loc)
    layer_p = mtp_params["layer"]
    h_attn, new_kvs = full_gated_attention_rows(
        rmsnorm_zero(x, layer_p["ln1"], loc.rms_norm_eps),
        layer_p,
        mtp_kvs,
        positions,
        valid_lens,
        loc,
        tp_reduce=tp_psum,
        rope_offset=loc.mtp_rope_offset,
        use_dynamic_slice=use_dynamic_slice,
    )
    x = x + h_attn
    h_out = x + mlp_swiglu(rmsnorm_zero(x, layer_p["ln2"], loc.rms_norm_eps), layer_p, tp_reduce=tp_psum)
    h_normed = rmsnorm_zero(h_out, mtp_params["norm"], loc.rms_norm_eps)
    h_recur = h_normed if loc.mtp_recur_post_norm else h_out
    return h_normed, h_recur, new_kvs


# ---------------------------------------------------------------------------
# Prefill streaming and plain decode_rows synchronization
# ---------------------------------------------------------------------------


def mtp_prefill_chunk(
    tokens: jax.Array,
    h_backbone: jax.Array,
    h_carry: jax.Array,
    embed_local: jax.Array,
    mtp_params: dict[str, Any],
    mtp_kv: dict[str, jax.Array],
    pos: jax.Array | int,
    valid_len: jax.Array | int,
    loc: LocalCfg,
) -> tuple[dict[str, jax.Array], jax.Array]:
    """Update MTP KV cache for one prefill chunk while dragging only `h_carry [1, D]`.

    Handles both `pos == 0` (`mtp_valid_len = max(valid_len - 1, 0)`, covering L=1 cleanly)
    and `pos > 0` (`mtp_pos = pos - 1`, covering L=piece+1 with 0 gaps) in one branchless graph.
    """
    t_len = tokens.shape[0]
    pos_i32 = jnp.asarray(pos, dtype=jnp.int32)
    valid_i32 = jnp.clip(jnp.asarray(valid_len, dtype=jnp.int32), jnp.int32(0), jnp.int32(t_len))
    is_first = pos_i32 == jnp.int32(0)

    toks_shifted = jnp.concatenate([tokens[1:], tokens[-1:]], axis=0)
    h_shifted = jnp.concatenate([h_carry.astype(h_backbone.dtype), h_backbone[:-1]], axis=0)

    mtp_toks = jnp.where(is_first, toks_shifted, tokens)
    mtp_h = jnp.where(is_first, h_backbone, h_shifted)
    mtp_pos = jnp.where(is_first, jnp.int32(0), pos_i32 - jnp.int32(1))
    mtp_valid = jnp.where(is_first, jnp.maximum(valid_i32 - jnp.int32(1), jnp.int32(0)), valid_i32)

    _, _, new_kv = mtp_layer_forward(
        mtp_toks,
        mtp_h,
        embed_local,
        mtp_params,
        mtp_kv,
        mtp_pos,
        mtp_valid,
        loc,
        use_dynamic_slice=False,
    )

    last_idx = jnp.clip(valid_i32 - jnp.int32(1), jnp.int32(0), jnp.int32(t_len - 1))
    new_h_carry = jnp.where(valid_i32 > 0, h_backbone[last_idx][None, :], h_carry.astype(h_backbone.dtype))
    return new_kv, new_h_carry


def mtp_sync_step_rows(
    tokens: jax.Array,
    h_carry_rows: list[jax.Array],
    h_backbone_rows: jax.Array,
    embed_local: jax.Array,
    mtp_params: dict[str, Any],
    mtp_kvs: list[dict[str, jax.Array]],
    positions: jax.Array,
    loc: LocalCfg,
) -> tuple[list[dict[str, jax.Array]], list[jax.Array]]:
    """Sync MTP KV cache at the end of plain `decode_rows` (T=1, no lm_head).

    Feeds `(tokens[b], h_carry[b])` at physical MTP slot `positions[b] - 1` (requiring
    `positions[b] >= 1`) and advances `h_carry[b] = h_backbone_rows[b, 0:1]`.
    """
    bsz = tokens.shape[0]
    pos_i32 = jnp.asarray(positions, dtype=jnp.int32)
    mtp_pos = jnp.maximum(pos_i32 - jnp.int32(1), jnp.int32(0))
    valid_lens = jnp.where(pos_i32 >= jnp.int32(1), jnp.int32(1), jnp.int32(0))

    h_prev = jnp.stack(h_carry_rows, axis=0)  # [B, 1, D]
    toks_2d = tokens[:, None]  # [B, 1]
    _, _, new_kvs = mtp_layer_forward_rows(
        toks_2d,
        h_prev,
        embed_local,
        mtp_params,
        mtp_kvs,
        mtp_pos,
        valid_lens,
        loc,
        use_dynamic_slice=False,
    )
    new_h_carries = [h_backbone_rows[b, :1, :].astype(h_carry_rows[b].dtype) for b in range(bsz)]
    return new_kvs, new_h_carries


# ---------------------------------------------------------------------------
# Draft sampling helper, Bootstrap (mtp_start_rows), and 3-Phase MTP locals
# ---------------------------------------------------------------------------


def _sample_draft_from_probs(
    logits_local: jax.Array,
    temperature: jax.Array,
    top_p: jax.Array,
    top_k: jax.Array,
    key: jax.Array,
    probs_fn: Callable[..., tuple[jax.Array, jax.Array]],
    n_cand_draft: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Draw 1 draft token per row directly from `probs_fn(..., n_cand=n_cand_draft)` so q is exact."""
    cand, q = probs_fn(logits_local, temperature, top_p, top_k, n_cand=n_cand_draft)  # [B, K_d]
    log_q = jnp.where(q > 0.0, jnp.log(jnp.maximum(q, 1e-30)), -jnp.inf)
    draw_idx = jax.random.categorical(key, log_q, axis=-1)  # [B]
    b_idx = jnp.arange(cand.shape[0], dtype=jnp.int32)
    tok = cand[b_idx, draw_idx].astype(jnp.int32)
    return tok, cand, q


def mtp_start_rows_local(
    anchor_toks: jax.Array,
    h_carry_rows: list[jax.Array],
    embed_local: jax.Array,
    lm_head_local: jax.Array,
    mtp_params: dict[str, Any],
    mtp_kvs: list[dict[str, jax.Array]],
    positions: jax.Array,
    temperature: jax.Array,
    top_p: jax.Array,
    top_k: jax.Array,
    key: jax.Array,
    loc: LocalCfg,
    *,
    probs_fn: Callable[..., tuple[jax.Array, jax.Array]],
    n_cand_draft: int = 64,
    num_drafts: int = 3,
) -> tuple[jax.Array, jax.Array, jax.Array, list[dict[str, jax.Array]], jax.Array]:
    """Bootstrap MTP drafts `[d1, d2, d3]` + `(cand, q)` after prefill or plain decode_rows.

    Writes confirmed slot `pos[b] - 1` = `(anchor_toks[b], h_carry[b])` at d=0, then
    speculatively runs d=1 at `pos[b]` and d=2 at `pos[b] + 1`.
    """
    bsz = anchor_toks.shape[0]
    pos_i32 = jnp.asarray(positions, dtype=jnp.int32)
    splits = jax.random.split(key, num_drafts + 1)
    draft_keys, next_key = splits[:num_drafts], splits[num_drafts]

    tok_cur = anchor_toks.astype(jnp.int32)[:, None]  # [B, 1]
    h_cur = jnp.stack(h_carry_rows, axis=0)  # [B, 1, D]
    kvs = mtp_kvs

    draft_toks: list[jax.Array] = []
    cands: list[jax.Array] = []
    qs: list[jax.Array] = []

    for d in range(num_drafts):
        slot_pos = pos_i32 - jnp.int32(1) + jnp.int32(d)
        valid_d = ((slot_pos >= jnp.int32(0)) & (slot_pos < jnp.int32(loc.max_len))).astype(jnp.int32)
        h_lm, h_rec, kvs = mtp_layer_forward_rows(
            tok_cur,
            h_cur,
            embed_local,
            mtp_params,
            kvs,
            slot_pos,
            valid_d,
            loc,
            use_dynamic_slice=False,
        )
        logits_local = dot_t(h_lm[:, 0, :], lm_head_local)  # fp32[B, V_local]
        tok_next, cand_d, q_d = _sample_draft_from_probs(
            logits_local, temperature, top_p, top_k, draft_keys[d], probs_fn, n_cand_draft
        )
        draft_toks.append(tok_next)
        cands.append(cand_d)
        qs.append(q_d)
        tok_cur = tok_next[:, None]
        h_cur = h_rec

    return (
        jnp.stack(draft_toks, axis=1),  # int32[B, 3]
        jnp.stack(cands, axis=1),  # int32[B, 3, K_d]
        jnp.stack(qs, axis=1),  # fp32[B, 3, K_d]
        kvs,
        next_key,
    )


def spec_accept_and_replay_local(
    logits_target_local: jax.Array,
    drafts: jax.Array,
    cand: jax.Array,
    q: jax.Array,
    gdn_states_all: list[list[dict[str, jax.Array]]],
    kins_all: list[list[dict[str, jax.Array]]],
    temperature: jax.Array,
    top_p: jax.Array,
    top_k: jax.Array,
    stop_ids_arr: jax.Array,
    key: jax.Array,
    loc: LocalCfg,
    *,
    probs_fn: Callable[..., tuple[jax.Array, jax.Array]],
    accept_fn: Callable[..., tuple[jax.Array, jax.Array]],
    n_cand_target: int = 2048,
) -> tuple[
    jax.Array,
    jax.Array,
    list[list[dict[str, jax.Array]]],
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Phase 2 AOT kernel: rejection sampling + exact GDN state/conv replay for all GDN layers.

    Explicitly splits `key` into 6 subkeys: `(k_d0, k_d1, k_d2, k_u, k_r, next_key)`.
    `gdn_states_all` has shape `[num_gdn_layers][B]` and is donated in-place at the AOT boundary.
    """
    bsz, t_ver, v_local = logits_target_local.shape
    k_d0, k_d1, k_d2, k_u, k_r, next_key = jax.random.split(key, 6)

    # Expand per-row sampling controls from scalar or [B] -> [B * T] for batched device_probs
    def _expand_bt(arr: jax.Array, dtype: jnp.dtype) -> jax.Array:
        a = jnp.asarray(arr, dtype=dtype)
        if a.size == 1:
            return a.reshape(())
        return jnp.repeat(a.reshape(bsz), t_ver, axis=0)

    temp_bt = _expand_bt(temperature, jnp.float32)
    top_p_bt = _expand_bt(top_p, jnp.float32)
    top_k_bt = _expand_bt(top_k, jnp.int32)

    gidx_bt, p_bt = probs_fn(
        logits_target_local.reshape(bsz * t_ver, v_local),
        temp_bt,
        top_p_bt,
        top_k_bt,
        n_cand=n_cand_target,
    )
    c_size = gidx_bt.shape[-1]
    gidx = gidx_bt.reshape(bsz, t_ver, c_size)
    p = p_bt.reshape(bsz, t_ver, c_size)

    a, bonus = accept_fn(gidx, p, drafts, cand, q, k_u, k_r, stop_ids=stop_ids_arr)
    n_keep = a + jnp.int32(1)  # int32[B] in {1, 2, 3, 4}

    new_gdn_all: list[list[dict[str, jax.Array]]] = []
    for layer_states, layer_kins in zip(gdn_states_all, kins_all, strict=True):
        new_rows: list[dict[str, jax.Array]] = []
        for b in range(bsz):
            st_b = layer_states[b]
            kin_b = layer_kins[b]
            new_conv = conv_replay(kin_b["conv_hist"], n_keep[b], loc.conv_k)
            new_rec = gdn_replay(
                st_b["rec"],
                kin_b["k"],
                kin_b["v"],
                kin_b["exp_g"],
                kin_b["beta"],
                n_keep[b],
                rec_prec=loc.gdn_rec_prec,
            )
            new_rows.append({"conv": new_conv, "rec": new_rec})
        new_gdn_all.append(new_rows)

    return a, bonus, new_gdn_all, k_d0, k_d1, k_d2, next_key


def mtp_propose_rows_local(
    drafts_prev: jax.Array,
    bonus: jax.Array,
    a: jax.Array,
    h_backbone: jax.Array,
    embed_local: jax.Array,
    lm_head_local: jax.Array,
    mtp_params: dict[str, Any],
    mtp_kvs: list[dict[str, jax.Array]],
    positions: jax.Array,
    temperature: jax.Array,
    top_p: jax.Array,
    top_k: jax.Array,
    k_d0: jax.Array,
    k_d1: jax.Array,
    k_d2: jax.Array,
    loc: LocalCfg,
    *,
    probs_fn: Callable[..., tuple[jax.Array, jax.Array]],
    n_cand_draft: int = 64,
    carry_dtype: jnp.dtype | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, list[dict[str, jax.Array]], list[jax.Array]]:
    """Phase 3 AOT kernel: fuse Phase E + d=0 (T=4), run d=1 & d=2 (T=1), and update h_carry.

    Explicitly updates `new_h_carry[b] = h_backbone[b, a[b]]` at cycle end so switching
    from MTP to plain `decode_rows` or `SnapStore` always sees the exact confirmed `h_{L-1}`.
    """
    bsz = bonus.shape[0]
    b_idx = jnp.arange(bsz, dtype=jnp.int32)
    pos_i32 = jnp.asarray(positions, dtype=jnp.int32)
    n_keep = a + jnp.int32(1)  # int32[B] in {1, 2, 3, 4}

    # Fused Phase E + d=0: [d1, d2, d3, bonus] with slot `a[b]` replaced by `bonus[b]`
    toks_4 = jnp.concatenate([drafts_prev.astype(jnp.int32), bonus.astype(jnp.int32)[:, None]], axis=1)
    toks_4 = toks_4.at[b_idx, a].set(bonus.astype(jnp.int32))

    # Write confirmed slots L .. L + a[b] cleanly (padding slots a[b]+1..3 dropped via mode="drop")
    h_lm_4, h_rec_4, kvs = mtp_layer_forward_rows(
        toks_4,
        h_backbone,
        embed_local,
        mtp_params,
        mtp_kvs,
        pos_i32,
        n_keep,
        loc,
        use_dynamic_slice=False,
    )

    # d=0 draft sampled from position a[b] (corresponding to newly confirmed `(bonus, h_backbone[a])`)
    h_lm_0 = h_lm_4[b_idx, a]  # [B, D]
    h_rec_0 = h_rec_4[b_idx, a][:, None, :]  # [B, 1, D]
    logits_0 = dot_t(h_lm_0, lm_head_local)
    d1, cand_0, q_0 = _sample_draft_from_probs(logits_0, temperature, top_p, top_k, k_d0, probs_fn, n_cand_draft)

    # d=1 at slot L + a + 1 (OOB-safe mode="drop" avoids overwriting max_len - 1 near context end)
    slot_1 = pos_i32 + a + jnp.int32(1)
    valid_1 = ((slot_1 >= jnp.int32(0)) & (slot_1 < jnp.int32(loc.max_len))).astype(jnp.int32)
    h_lm_1, h_rec_1, kvs = mtp_layer_forward_rows(
        d1[:, None],
        h_rec_0,
        embed_local,
        mtp_params,
        kvs,
        slot_1,
        valid_1,
        loc,
        use_dynamic_slice=False,
    )
    logits_1 = dot_t(h_lm_1[:, 0, :], lm_head_local)
    d2, cand_1, q_1 = _sample_draft_from_probs(logits_1, temperature, top_p, top_k, k_d1, probs_fn, n_cand_draft)

    # d=2 at slot L + a + 2 (OOB-safe mode="drop")
    slot_2 = pos_i32 + a + jnp.int32(2)
    valid_2 = ((slot_2 >= jnp.int32(0)) & (slot_2 < jnp.int32(loc.max_len))).astype(jnp.int32)
    h_lm_2, _, kvs = mtp_layer_forward_rows(
        d2[:, None],
        h_rec_1,
        embed_local,
        mtp_params,
        kvs,
        slot_2,
        valid_2,
        loc,
        use_dynamic_slice=False,
    )
    logits_2 = dot_t(h_lm_2[:, 0, :], lm_head_local)
    d3, cand_2, q_2 = _sample_draft_from_probs(logits_2, temperature, top_p, top_k, k_d2, probs_fn, n_cand_draft)

    # Mandatory h_carry update: h_backbone[b, a[b]] = hidden state of last committed backbone token
    out_dtype = h_backbone.dtype if carry_dtype is None else carry_dtype
    new_h_carries = [h_backbone[b, a[b]][None, :].astype(out_dtype) for b in range(bsz)]

    return (
        jnp.stack([d1, d2, d3], axis=1),  # int32[B, 3]
        jnp.stack([cand_0, cand_1, cand_2], axis=1),  # int32[B, 3, K_d]
        jnp.stack([q_0, q_1, q_2], axis=1),  # fp32[B, 3, K_d]
        kvs,
        new_h_carries,
    )
