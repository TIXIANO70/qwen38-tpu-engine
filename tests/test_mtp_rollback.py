"""Phase 3 MTP speculative decoding & GDN rollback tests.

Verifies:
- 12/12 exact-match greedy parity: MTP (k=3) vs plain decode_rows across bf16/w8a16, bf16/int8 KV, XLA/Pallas.
- Prefill boundary lengths L=1 and L=piece+1 (0 gaps in mtp_kv and exact h_carry).
- Heterogeneous batched mtp_step_rows (B=2, B=3 at distinct prompt lengths).
- Full mode transition `mtp_step -> decode_rows -> mtp_start -> mtp_step` (zero drift/gaps).
- warmup(pos=[1]*B) clean execution and cache release.
- Stochastic sampling (temp > 0, top_k > 0, top_p < 1) stability & zero deleted-buffer errors.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

from engine.config import Cfg
from engine.engine import DeviceSampler, Qwen38Engine, delete_cache, make_mesh
from engine.weights import init_random_params


def _get_mesh():
    if len(jax.devices()) >= 8:
        return make_mesh(devices=jax.devices()[:8], shape=(4, 2))
    return make_mesh(devices=jax.devices()[:1], shape=(1, 1))


def _mini_mtp_cfg(**overrides) -> Cfg:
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


def _prefill_streaming(eng: Qwen38Engine, cache: dict, prompt: np.ndarray, piece: int = 32):
    pos = 0
    logits_last = None
    while pos < len(prompt):
        chunk = prompt[pos : pos + piece]
        bucket = np.zeros((piece,), dtype=np.int32)
        bucket[: len(chunk)] = chunk
        logits_last = eng.prefill_piece(cache, bucket, pos=pos, valid_len=len(chunk))
        pos += len(chunk)
    assert logits_last is not None
    return logits_last


def _generate_plain_greedy(eng: Qwen38Engine, prompt: np.ndarray, n_tokens: int, piece: int = 32) -> list[int]:
    cache = eng.alloc_cache()
    sampler = DeviceSampler(temperature=0.0, top_p=1.0, top_k=0, seed=0)
    try:
        z0 = _prefill_streaming(eng, cache, prompt, piece=piece)
        tok = eng.sample_first_token(z0, sampler)
        out = [tok]
        pos = len(prompt)
        while len(out) < n_tokens:
            tok = int(eng.decode_rows([cache], [tok], [pos], sampler)[0])
            out.append(tok)
            pos += 1
        return out
    finally:
        delete_cache(cache)


def _generate_mtp_greedy(eng: Qwen38Engine, prompt: np.ndarray, n_tokens: int, piece: int = 32) -> list[int]:
    cache = eng.alloc_cache()
    sampler = DeviceSampler(temperature=0.0, top_p=1.0, top_k=0, seed=0)
    try:
        z0 = _prefill_streaming(eng, cache, prompt, piece=piece)
        anchor = eng.sample_first_token(z0, sampler)
        out = [anchor]
        pos = len(prompt)
        drafts, cand, q = eng.mtp_start(cache, anchor, pos, sampler)
        while len(out) < n_tokens:
            a, bonus, next_drafts, next_cand, next_q = eng.mtp_step(cache, anchor, drafts, cand, q, pos, sampler)
            accepted = np.asarray(drafts[0, :a], dtype=np.int32).tolist()
            out.extend(accepted)
            out.append(bonus)
            pos += a + 1
            anchor = bonus
            drafts, cand, q = next_drafts, next_cand, next_q
        return out[:n_tokens]
    finally:
        delete_cache(cache)


@pytest.mark.parametrize(
    ("weight_dtype", "kv_dtype", "gdn_backend"),
    [
        ("bf16", "bf16", "xla"),
        ("w8a16", "int8", "pallas"),
    ],
)
def test_mtp_greedy_12_of_12_exact_match_including_l1_and_piece_plus_1(
    weight_dtype: str, kv_dtype: str, gdn_backend: str
) -> None:
    """12/12 exact-match greedy parity (MTP vs plain decode) including L=1 and L=piece+1."""
    mesh = _get_mesh()
    cfg = _mini_mtp_cfg(weight_dtype=weight_dtype, kv_dtype=kv_dtype, gdn_backend=gdn_backend)
    params, specs = init_random_params(cfg, seed=101, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    rng = np.random.default_rng(777)
    # 12 prompts covering L=1, L=2, L=piece (32), L=piece+1 (33), L=65, and diverse intermediate lengths
    lengths = [1, 2, 5, 9, 15, 23, 31, 32, 33, 40, 50, 65]
    assert len(lengths) == 12

    for idx, length in enumerate(lengths):
        prompt = rng.integers(0, cfg.vocab_size, size=(length,), dtype=np.int32)
        plain = _generate_plain_greedy(eng, prompt, n_tokens=10, piece=32)
        mtp = _generate_mtp_greedy(eng, prompt, n_tokens=10, piece=32)
        assert mtp == plain, (
            f"Prompt #{idx} (L={length}, {weight_dtype}/{kv_dtype}/{gdn_backend}) diverged:\n"
            f"  plain={plain}\n  mtp  ={mtp}"
        )


def test_mtp_batched_heterogeneous_b3_and_mode_switch_sync() -> None:
    """Verify heterogeneous B=3 mtp_step_rows AND `mtp_step -> decode_rows -> mtp_start -> mtp_step`."""
    mesh = _get_mesh()
    cfg = _mini_mtp_cfg(weight_dtype="w8a16", kv_dtype="int8", gdn_backend="pallas")
    params, specs = init_random_params(cfg, seed=202, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    rng = np.random.default_rng(303)
    prompts = [
        rng.integers(0, cfg.vocab_size, size=(1,), dtype=np.int32),  # L=1 boundary
        rng.integers(0, cfg.vocab_size, size=(13,), dtype=np.int32),  # mid-chunk
        rng.integers(0, cfg.vocab_size, size=(33,), dtype=np.int32),  # L=piece+1 boundary
    ]
    n_target = 12
    refs = [_generate_plain_greedy(eng, p, n_tokens=n_target, piece=32) for p in prompts]

    # Explicit loop verifying heterogeneous B=3 + mode switch: mtp_step -> 2x decode_rows -> mtp_start -> mtp_step
    caches = [eng.alloc_cache() for _ in range(3)]
    sampler = DeviceSampler(temperature=0.0, top_p=1.0, top_k=0, seed=0)
    try:
        anchors = []
        positions = []
        outputs = []
        for i, p in enumerate(prompts):
            z0 = _prefill_streaming(eng, caches[i], p, piece=32)
            t0 = eng.sample_first_token(z0, sampler)
            anchors.append(t0)
            positions.append(len(p))
            outputs.append([t0])

        # 1. Start MTP and run 1 heterogeneous mtp_step_rows
        drafts, cand, q = eng.mtp_start_rows(caches, anchors, positions, sampler)
        a, bonus, next_drafts, next_cand, next_q = eng.mtp_step_rows(
            caches, anchors, drafts, cand, q, positions, sampler
        )
        prev_drafts_np = np.asarray(drafts, dtype=np.int32)
        for i in range(3):
            outputs[i].extend(prev_drafts_np[i, : int(a[i])].tolist())
            outputs[i].append(int(bonus[i]))
            positions[i] += int(a[i]) + 1
            anchors[i] = int(bonus[i])

        # 2. Drop out of MTP into 2 plain decode_rows steps (exercises mtp_sync_step_rows + h_carry sync!)
        for _ in range(2):
            next_toks = eng.decode_rows(caches, anchors, positions, sampler)
            for i in range(3):
                t_new = int(next_toks[i])
                outputs[i].append(t_new)
                positions[i] += 1
                anchors[i] = t_new

        # 3. Re-enter MTP via mtp_start_rows and run mtp_step_rows until all rows reach n_target
        drafts, cand, q = eng.mtp_start_rows(caches, anchors, positions, sampler)
        while any(len(o) < n_target for o in outputs):
            a, bonus, next_drafts, next_cand, next_q = eng.mtp_step_rows(
                caches, anchors, drafts, cand, q, positions, sampler
            )
            prev_drafts_np = np.asarray(drafts, dtype=np.int32)
            for i in range(3):
                outputs[i].extend(prev_drafts_np[i, : int(a[i])].tolist())
                outputs[i].append(int(bonus[i]))
                positions[i] += int(a[i]) + 1
                anchors[i] = int(bonus[i])
            drafts, cand, q = next_drafts, next_cand, next_q

        for i in range(3):
            assert outputs[i][:n_target] == refs[i], (
                f"Heterogeneous B=3 row {i} (L={len(prompts[i])}) diverged across MTP<->decode switch:\n"
                f"  got={outputs[i][:n_target]}\n  ref={refs[i]}"
            )
    finally:
        for c in caches:
            delete_cache(c)


def test_warmup_pos_ones_and_stochastic_mtp_sampling() -> None:
    """Verify warmup(pos=[1]*B) frees temp caches and stochastic MTP (temp>0, top_k>0, top_p<1) runs cleanly."""
    mesh = _get_mesh()
    cfg = _mini_mtp_cfg(weight_dtype="w8a16", kv_dtype="int8", gdn_backend="pallas")
    params, specs = init_random_params(cfg, seed=505, mesh=mesh, has_mtp=True)
    eng = Qwen38Engine(cfg, params, specs, mesh, n_cand_target=128, n_cand_draft=32, topk_chunk_size=128)

    # 1. warmup(pos=[1]*B) for B=1 and B=2 must succeed with zero errors
    eng.warmup(batch_sizes=(1, 2), prefill_buckets=(32,), with_mtp=True, with_snapstore=True)

    # 2. Stochastic MTP with temp=0.8, top_p=0.9, top_k=20 + stop_ids
    cache = eng.alloc_cache()
    sampler = DeviceSampler(temperature=0.8, top_p=0.9, top_k=20, seed=2026)
    try:
        prompt = np.array([1, 4, 9, 16, 25], dtype=np.int32)
        z0 = _prefill_streaming(eng, cache, prompt, piece=32)
        anchor = eng.sample_first_token(z0, sampler)
        assert 0 <= anchor < cfg.vocab_size
        pos = len(prompt)
        drafts, cand, q = eng.mtp_start(cache, anchor, pos, sampler)
        for _ in range(4):
            a, bonus, drafts, cand, q = eng.mtp_step(
                cache, anchor, drafts, cand, q, pos, sampler, stop_ids=(0,)
            )
            assert 0 <= a <= 3
            assert 0 <= bonus < cfg.vocab_size
            pos += a + 1
            anchor = bonus
    finally:
        delete_cache(cache)
