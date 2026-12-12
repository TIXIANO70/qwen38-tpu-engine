"""Phase 3 DeviceSampler tests: V=4096 chunked_top_k, dynamic top_k/top_p, bf16 ties, spec_accept."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec as P

from engine.engine import (
    DeviceSampler,
    chunked_top_k,
    device_probs,
    device_sample,
    make_mesh,
    spec_accept,
)


def _get_mesh():
    if len(jax.devices()) >= 8:
        return make_mesh(devices=jax.devices()[:8], shape=(4, 2))
    return make_mesh(devices=jax.devices()[:1], shape=(1, 1))


def test_chunked_top_k_exact_on_v4096() -> None:
    """Verify chunked_top_k matches full lax.top_k bit-for-bit on V=4096 with multiple chunks."""
    rng = np.random.default_rng(123)
    z = jnp.asarray(rng.standard_normal((4, 4096)).astype(np.float32))
    k = 64
    vals_c, idx_c = chunked_top_k(z, k, chunk_size=256)
    vals_ref, idx_ref = lax.top_k(z, k)

    np.testing.assert_array_equal(np.asarray(vals_c), np.asarray(vals_ref))
    np.testing.assert_array_equal(np.asarray(idx_c), np.asarray(idx_ref))


def test_device_sampler_v4096_topk_zero_topk10_topp1_ties_and_greedy() -> None:
    """Test V=4096 on-chip sampling: top_k=0, top_k=10+top_p=1.0, bf16 & 1-ULP ties, temp=0."""
    mesh = _get_mesh()
    vocab_size = 4096
    n_cand = 256
    chunk_sz = 128  # exercises multi-chunk chunked_top_k even on V_local=512 (TP=8)

    rng = np.random.default_rng(42)
    z_np = rng.standard_normal((3, vocab_size)).astype(np.float32) * 2.0
    # Row 0: normal distinct logits
    # Row 1: heavy bf16 ties right across the top_k=10 boundary (20 identical values!)
    z_np[1] = -5.0
    z_np[1, :5] = np.array([10.0, 9.5, 9.0, 8.5, 8.0], dtype=np.float32)
    z_np[1, 5:25] = np.float32(ml_dtypes.bfloat16(7.0))
    # Row 2: 1-ULP adjacent floats right at rank k=10 (tests provably exact min(vals >= lo) snapping!)
    base = np.float32(5.0)
    z_np[2] = -5.0
    for i in range(15):
        z_np[2, i] = np.nextafter(base, np.float32(np.inf)) if i < 9 else base
    z_np[2, 0] = np.float32(6.0)  # unique argmax

    z_dev = jax.device_put(jnp.asarray(z_np), NamedSharding(mesh, P(None, ("kv", "rep"))))

    def _run_probs(z_in, temp, top_p, top_k):
        return jax.jit(
            jax.shard_map(
                lambda zl, t, tp, tk: device_probs(zl, t, tp, tk, n_cand=n_cand, topk_chunk_size=chunk_sz),
                mesh=mesh,
                in_specs=(P(None, ("kv", "rep")), P(), P(), P()),
                out_specs=(P(), P()),
                check_vma=False,
            )
        )(z_in, temp, top_p, top_k)

    # 1. top_k = 0 (disabled) + top_p = 1.0 -> all n_cand candidates get positive mass, sums to 1
    gidx0, p0 = _run_probs(z_dev, jnp.float32(1.0), jnp.float32(1.0), jnp.int32(0))
    p0_np = np.asarray(p0)
    assert gidx0.shape == (3, n_cand)
    np.testing.assert_allclose(p0_np.sum(axis=-1), 1.0, atol=1e-5)
    assert np.all(np.sum(p0_np > 0.0, axis=-1) == n_cand)

    # 2. top_k = 10 + top_p = 1.0 -> EXACTLY 10 positive-probability tokens on ALL 3 rows (normal, bf16 ties, 1-ULP)!
    gidx10, p10 = _run_probs(z_dev, jnp.float32(1.0), jnp.float32(1.0), jnp.int32(10))
    p10_np = np.asarray(p10)
    gidx10_np = np.asarray(gidx10)
    np.testing.assert_allclose(p10_np.sum(axis=-1), 1.0, atol=1e-5)
    for row in range(3):
        nz = int(np.sum(p10_np[row] > 0.0))
        assert nz == 10, f"Row {row} expected exactly 10 tokens for top_k=10, top_p=1.0, got {nz}"
        # Every selected token on row 0 must be in the true top-10 of z_np[0]
        if row == 0:
            true_top10 = set(np.argsort(z_np[0])[-10:].tolist())
            sel_top10 = set(gidx10_np[0, p10_np[0] > 0.0].tolist())
            assert sel_top10 == true_top10

    # 3. temp = 0.0 -> exact global argmax one-hot
    gidx_g, p_g = _run_probs(z_dev, jnp.float32(0.0), jnp.float32(0.9), jnp.int32(10))
    for row in range(3):
        best_id = int(np.asarray(gidx_g)[row, int(np.argmax(np.asarray(p_g)[row]))])
        assert best_id == int(np.argmax(z_np[row]))
        np.testing.assert_allclose(float(np.max(np.asarray(p_g)[row])), 1.0, atol=1e-6)

    # 4. Tiny top_p = 1e-4 must still keep is_argmax (never all -inf / NaN)
    _, p_tiny = _run_probs(z_dev, jnp.float32(1.0), jnp.float32(1e-4), jnp.int32(20))
    assert np.all(np.isfinite(np.asarray(p_tiny)))
    np.testing.assert_allclose(np.asarray(p_tiny).sum(axis=-1), 1.0, atol=1e-5)

    # 5. DeviceSampler bind + device_sample matches greedy argmax when temp=0
    sampler = DeviceSampler(temperature=0.0, top_p=0.95, top_k=20, seed=7)
    t_d, tp_d, tk_d, key_d = sampler.bind(mesh)
    toks = jax.jit(
        jax.shard_map(
            lambda zl, t, tp, tk, k: device_sample(zl, t, tp, tk, k, n_cand=n_cand, topk_chunk_size=chunk_sz),
            mesh=mesh,
            in_specs=(P(None, ("kv", "rep")), P(), P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        )
    )(z_dev, t_d, tp_d, tk_d, key_d)
    np.testing.assert_array_equal(np.asarray(toks), np.argmax(z_np, axis=-1))


def test_spec_accept_sum_r_zero_fallback_stop_ids_and_unbiased_distribution() -> None:
    """Verify spec_accept fallback (p==q -> sum(r)==0), stop_ids handling, and exact marginal distribution."""
    # 1. Exact fallback when p_a == q_on_a (residual r == 0 everywhere) + stop_ids
    bsz, t_ver, c_sz, k_d = 3, 4, 8, 4
    gidx = jnp.broadcast_to(jnp.arange(c_sz, dtype=jnp.int32)[None, None, :], (bsz, t_ver, c_sz))
    # Row 0: target = one-hot on [1, 2, 3, 4], drafts = [1, 2, 3], stop_ids=(2,) -> stops at draft 1 (a=1, bonus=2)
    # Row 1: target = one-hot on [1, 5, 3, 4], drafts = [1, 2, 3], stop_ids=(2,) -> draft 1 REJECTED (a=1, bonus=5)
    # Row 2: p_0 == q_0 exactly (r == 0), draft 0 rejected via forced high q_d -> falls back cleanly to p_a!
    p = np.zeros((bsz, t_ver, c_sz), dtype=np.float32)
    for t, tok in enumerate([1, 2, 3, 4]):
        p[0, t, tok] = 1.0
    for t, tok in enumerate([1, 5, 3, 4]):
        p[1, t, tok] = 1.0
    p[2, 0, :4] = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    p[2, 1:, 0] = 1.0

    drafts = jnp.asarray([[1, 2, 3], [1, 2, 3], [0, 0, 0]], dtype=jnp.int32)
    cand = jnp.broadcast_to(jnp.arange(k_d, dtype=jnp.int32)[None, None, :], (bsz, t_ver - 1, k_d))
    q = np.zeros((bsz, t_ver - 1, k_d), dtype=np.float32)
    q[0, 0, 1] = q[0, 1, 2] = q[0, 2, 3] = 1.0
    q[1, 0, 1] = q[1, 1, 2] = q[1, 2, 3] = 1.0
    # On row 2 pos 0, q matches p (so max(p - q, 0) == 0 everywhere!), but set q[2,0,0]=0.999 to force rejection
    q[2, 0, :4] = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    # Make draft[2,0] = 7 (not in p[2,0] support -> p_d=0 -> rejected with r = max(p - q, 0) == 0!)
    drafts = drafts.at[2, 0].set(7)

    k_u, k_r = jax.random.split(jax.random.PRNGKey(99))
    a, bonus = spec_accept(gidx, jnp.asarray(p), drafts, cand, jnp.asarray(q), k_u, k_r, stop_ids=(2,))
    a_np, b_np = np.asarray(a), np.asarray(bonus)
    assert a_np[0] == 1 and b_np[0] == 2  # accepted stop draft 2 ended run and emitted as bonus
    assert a_np[1] == 1 and b_np[1] == 5  # rejected stop draft 2 resampled target token 5
    assert a_np[2] == 0 and b_np[2] in (0, 1, 2, 3)  # r==0 fell back cleanly to p_a support (0..3), zero NaN!

    # 2. Statistical unbiasedness: 1-step rejection sampling over 4000 trials matches exact target p
    n_trials = 4000
    p_target = np.array([0.45, 0.25, 0.15, 0.10, 0.05], dtype=np.float32)
    q_draft = np.array([0.15, 0.35, 0.20, 0.20, 0.10], dtype=np.float32)
    gidx_s = jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32)[None, None, :], (n_trials, 2, 5))
    p_s = jnp.broadcast_to(jnp.asarray(p_target)[None, None, :], (n_trials, 2, 5))
    cand_s = jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32)[None, None, :], (n_trials, 1, 5))
    q_s = jnp.broadcast_to(jnp.asarray(q_draft)[None, None, :], (n_trials, 1, 5))

    k_draw, k_u2, k_r2 = jax.random.split(jax.random.PRNGKey(2026), 3)
    d_draw = jax.random.categorical(k_draw, jnp.log(q_s[:, 0, :]), axis=-1)[:, None].astype(jnp.int32)
    a_s, bonus_s = spec_accept(gidx_s, p_s, d_draw, cand_s, q_s, k_u2, k_r2)
    # Emitted first token is draft[0] if accepted (a==1) else bonus (a==0)
    emitted = np.where(np.asarray(a_s) >= 1, np.asarray(d_draw[:, 0]), np.asarray(bonus_s))
    emp = np.bincount(emitted, minlength=5) / float(n_trials)
    max_tv = float(np.max(np.abs(emp - p_target)))
    assert max_tv < 0.03, f"Rejection sampling empirical dist {emp} drifted from target {p_target} (max_diff={max_tv:.4f})"
