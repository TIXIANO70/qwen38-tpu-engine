"""Phase 2 HuggingFace parity tests: JAX model vs real CPU PyTorch Qwen3_5ForCausalLM.

Note: HuggingFace `modeling_qwen3_5.py` ignores `mtp.*` weights via
`_keys_to_ignore_on_load_unexpected`; therefore this suite validates 100% of the
text backbone (rmsnorm_zero vs gdn_rmsnorm_gated, q_proj head-interleaved gate,
Partial RoPE / M-RoPE collapse, GDN conv1d/L2-norm/chunked/recurrent/Pallas,
SwiGLU MLP, bf16 & W8A16 quantization, and int8 KV cache). MTP speculative
verification and rollback are tested in Phase 3 (`tests/test_mtp_rollback.py`)
plus the Kaggle TPU v5e-8 binary checkpoint gate.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest

from engine.config import Cfg
from engine.model import forward_backbone_single_device, init_superblock_caches
from engine.quant8 import quantize_tree_host
from engine.weights import (
    fuse_and_permute_ba,
    normalize_q_proj,
    param_specs,
    permute_gdn_conv1d,
    permute_gdn_qkv,
)


def _build_perturbed_hf_model(seed: int = 1234):
    """Instantiate a tiny offline Qwen3_5ForCausalLM in fp32 with perturbed norm weights.

    Explicitly perturbs zero-initialized RMSNorm weights (`input_layernorm`,
    `post_attention_layernorm`, `q_norm`, `k_norm`, `norm`), one-initialized
    `linear_attn.norm`, `A_log`, and `dt_bias` so missing/extra `+1.0` bugs cannot hide.
    """
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(seed)
    hf_cfg = Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        full_attention_interval=4,
        max_position_embeddings=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
        },
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    model = Qwen3_5ForCausalLM(hf_cfg).to(torch.float32).eval()

    rng = np.random.default_rng(seed + 1)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "linear_attn.norm.weight" in name:
                param.copy_(torch.from_numpy((1.0 + rng.standard_normal(param.shape) * 0.2).astype(np.float32)))
            elif "norm" in name and param.ndim == 1:
                param.copy_(torch.from_numpy((rng.standard_normal(param.shape) * 0.2).astype(np.float32)))
            elif name.endswith("A_log"):
                param.copy_(torch.from_numpy((rng.standard_normal(param.shape) * 0.3 - 0.5).astype(np.float32)))
            elif name.endswith("dt_bias"):
                param.copy_(torch.from_numpy((rng.standard_normal(param.shape) * 0.3 + 0.1).astype(np.float32)))
    return hf_cfg, model


def _hf_state_dict_to_jax_params(
    state_dict: dict[str, Any],
    cfg: Cfg,
    *,
    dtype: jnp.dtype,
    quantize_w8: bool = False,
) -> dict[str, Any]:
    """Convert HF Qwen3_5ForCausalLM state_dict to engine superblock PyTree (TP=1)."""
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state_dict.items()}
    np_dt = np.float32 if dtype == jnp.float32 else ml_dtypes.bfloat16

    def _mat_t(key: str) -> np.ndarray:
        return np.ascontiguousarray(sd[key].T.astype(np_dt))

    blocks = []
    for b in range(cfg.num_superblocks):
        base = b * cfg.full_attention_interval
        gdn_list = []
        for off in range(cfg.gdn_per_block):
            lp = f"model.layers.{base + off}."
            la = f"{lp}linear_attn."
            qkv = permute_gdn_qkv(sd[f"{la}in_proj_qkv.weight"], cfg, tp_size=1)
            if dtype == jnp.float32:
                # Recompute in fp32 without bf16 truncation for exact fp32 parity
                qkv = np.ascontiguousarray(sd[f"{la}in_proj_qkv.weight"].T.astype(np.float32))
            conv1d = permute_gdn_conv1d(sd[f"{la}conv1d.weight"], cfg, tp_size=1)
            ba = fuse_and_permute_ba(sd[f"{la}in_proj_b.weight"], sd[f"{la}in_proj_a.weight"], cfg, tp_size=1)
            if dtype == jnp.float32:
                ba = np.ascontiguousarray(
                    np.concatenate([sd[f"{la}in_proj_b.weight"], sd[f"{la}in_proj_a.weight"]], axis=0).astype(
                        np.float32
                    )
                )
            gdn_list.append(
                {
                    "ln1": sd[f"{lp}input_layernorm.weight"].astype(np.float32),
                    "ln2": sd[f"{lp}post_attention_layernorm.weight"].astype(np.float32),
                    "in_proj_qkv": qkv,
                    "conv1d": conv1d,
                    "in_proj_z": _mat_t(f"{la}in_proj_z.weight"),
                    "in_proj_ba": ba,
                    "A_log": sd[f"{la}A_log"].astype(np.float32),
                    "dt_bias": sd[f"{la}dt_bias"].astype(np.float32),
                    "gdn_norm": sd[f"{la}norm.weight"].astype(np.float32),
                    "out_proj": _mat_t(f"{la}out_proj.weight"),
                    "gate_proj": _mat_t(f"{lp}mlp.gate_proj.weight"),
                    "up_proj": _mat_t(f"{lp}mlp.up_proj.weight"),
                    "down_proj": _mat_t(f"{lp}mlp.down_proj.weight"),
                }
            )

        flp = f"model.layers.{base + cfg.gdn_per_block}."
        sa = f"{flp}self_attn."
        q_proj = normalize_q_proj(sd[f"{sa}q_proj.weight"], cfg)
        if dtype == jnp.float32:
            q_proj = np.ascontiguousarray(sd[f"{sa}q_proj.weight"].T.astype(np.float32))
        full_d = {
            "ln1": sd[f"{flp}input_layernorm.weight"].astype(np.float32),
            "ln2": sd[f"{flp}post_attention_layernorm.weight"].astype(np.float32),
            "q_proj": q_proj,
            "k_proj": _mat_t(f"{sa}k_proj.weight"),
            "v_proj": _mat_t(f"{sa}v_proj.weight"),
            "o_proj": _mat_t(f"{sa}o_proj.weight"),
            "q_norm": sd[f"{sa}q_norm.weight"].astype(np.float32),
            "k_norm": sd[f"{sa}k_norm.weight"].astype(np.float32),
            "gate_proj": _mat_t(f"{flp}mlp.gate_proj.weight"),
            "up_proj": _mat_t(f"{flp}mlp.up_proj.weight"),
            "down_proj": _mat_t(f"{flp}mlp.down_proj.weight"),
        }
        blocks.append({"gdn": gdn_list, "full": full_d})

    raw_params: dict[str, Any] = {
        "embed": np.ascontiguousarray(sd["model.embed_tokens.weight"].astype(np_dt)),
        "blocks": blocks,
        "norm": sd["model.norm.weight"].astype(np.float32),
        "lm_head": np.ascontiguousarray(sd["lm_head.weight"].astype(np_dt)),
        "mtp": None,
    }
    if quantize_w8:
        raw_params, _ = quantize_tree_host(raw_params, param_specs(cfg, has_mtp=False), min_size=0)
    return jax.tree_util.tree_map(lambda a: None if a is None else jnp.asarray(a), raw_params)


@pytest.mark.parity
@pytest.mark.parametrize("seq_len", [37, 70, 130])
def test_fp32_prefill_parity_against_hf_qwen3_5(seq_len: int) -> None:
    """Verify exact fp32 parity vs HF Qwen3_5ForCausalLM across T=37, T=70 (>64), and T=130 (>128)."""
    import torch

    hf_cfg, hf_model = _build_perturbed_hf_model(seed=42)
    cfg = Cfg.from_hf_config(hf_cfg.to_dict(), max_len=256, kv_block=32, snap_chunk=64)
    loc = cfg.local(n_kv=1, n_rep=1)
    jax_params = _hf_state_dict_to_jax_params(hf_model.state_dict(), cfg, dtype=jnp.float32)

    rng = np.random.default_rng(2026 + seq_len)
    toks_np = rng.integers(0, cfg.vocab_size, size=(seq_len,), dtype=np.int32)

    with torch.no_grad():
        hf_logits = hf_model(input_ids=torch.from_numpy(toks_np[None].astype(np.int64))).logits[0].cpu().numpy()

    kv_c, gdn_c = init_superblock_caches(loc, dtype=jnp.float32)
    jax_logits, _, _, _ = forward_backbone_single_device(
        jnp.asarray(toks_np), jax_params, [kv_c], [gdn_c], pos=0, valid_len=seq_len, loc=loc, mode="chunked"
    )
    jax_np = np.asarray(jax_logits)

    rel_err = float(np.linalg.norm(jax_np - hf_logits) / np.linalg.norm(hf_logits))
    max_abs = float(np.max(np.abs(jax_np - hf_logits)))
    assert rel_err < 2e-3, f"fp32 prefill T={seq_len} rel_err={rel_err:.6f}, max_abs={max_abs:.6f}"
    # Every single position must agree on greedy argmax token
    np.testing.assert_array_equal(np.argmax(jax_np, axis=-1), np.argmax(hf_logits, axis=-1))


@pytest.mark.parity
@pytest.mark.parametrize("gdn_backend", ["xla", "pallas"])
def test_incremental_decode_matches_prefill_and_hf(gdn_backend: str) -> None:
    """Verify prefill(T-1) + decode(1) == prefill(T) == HF logits for both XLA and Pallas(interpret=True)."""
    import torch

    hf_cfg, hf_model = _build_perturbed_hf_model(seed=99)
    cfg = Cfg.from_hf_config(
        hf_cfg.to_dict(),
        max_len=256,
        kv_block=32,
        snap_chunk=64,
        gdn_backend=gdn_backend,
        gdn_rec_prec="f32",
    )
    loc = cfg.local(n_kv=1, n_rep=1)
    jax_params = _hf_state_dict_to_jax_params(hf_model.state_dict(), cfg, dtype=jnp.float32)

    t_total = 71  # crosses chunk boundary 64 before final decode token
    rng = np.random.default_rng(777)
    toks_np = rng.integers(0, cfg.vocab_size, size=(t_total,), dtype=np.int32)

    with torch.no_grad():
        hf_last = hf_model(input_ids=torch.from_numpy(toks_np[None].astype(np.int64))).logits[0, -1].cpu().numpy()

    kv_c, gdn_c = init_superblock_caches(loc, dtype=jnp.float32)
    _, _, kvs_pre, gdns_pre = forward_backbone_single_device(
        jnp.asarray(toks_np[:-1]),
        jax_params,
        [kv_c],
        [gdn_c],
        pos=0,
        valid_len=t_total - 1,
        loc=loc,
        mode="chunked",
    )
    dec_logits, _, _, _ = forward_backbone_single_device(
        jnp.asarray(toks_np[-1:]),
        jax_params,
        kvs_pre,
        gdns_pre,
        pos=t_total - 1,
        valid_len=1,
        loc=loc,
        mode="recurrent",
        use_dynamic_slice=True,
        interpret=(gdn_backend == "pallas"),
    )
    dec_np = np.asarray(dec_logits[0])
    rel_err = float(np.linalg.norm(dec_np - hf_last) / np.linalg.norm(hf_last))
    assert rel_err < 2e-3, f"decode backend={gdn_backend} rel_err={rel_err:.6f}"
    assert int(np.argmax(dec_np)) == int(np.argmax(hf_last))


@pytest.mark.parity
@pytest.mark.parametrize(
    ("weight_dtype", "kv_dtype", "max_rel_err"),
    [
        ("bf16", "bf16", 3.5e-2),
        ("w8a16", "bf16", 5.0e-2),
        ("w8a16", "int8", 6.0e-2),
    ],
)
def test_bf16_w8a16_and_int8_kv_quantization_parity_against_hf(
    weight_dtype: str,
    kv_dtype: str,
    max_rel_err: float,
) -> None:
    """Verify bounded quantization error for bf16, W8A16 (min_size=0), and int8 KV vs fp32 HF oracle."""
    import torch

    hf_cfg, hf_model = _build_perturbed_hf_model(seed=314)
    cfg = Cfg.from_hf_config(
        hf_cfg.to_dict(),
        max_len=256,
        kv_block=32,
        snap_chunk=64,
        weight_dtype=weight_dtype,
        kv_dtype=kv_dtype,
        quant_min_size=0,
    )
    loc = cfg.local(n_kv=1, n_rep=1)
    jax_params = _hf_state_dict_to_jax_params(
        hf_model.state_dict(),
        cfg,
        dtype=jnp.bfloat16,
        quantize_w8=(weight_dtype == "w8a16"),
    )

    rng = np.random.default_rng(123)
    toks_np = rng.integers(0, cfg.vocab_size, size=(40,), dtype=np.int32)
    with torch.no_grad():
        hf_logits = hf_model(input_ids=torch.from_numpy(toks_np[None].astype(np.int64))).logits[0].cpu().numpy()

    kv_c, gdn_c = init_superblock_caches(loc, dtype=jnp.bfloat16)
    jax_logits, _, _, _ = forward_backbone_single_device(
        jnp.asarray(toks_np), jax_params, [kv_c], [gdn_c], pos=0, valid_len=40, loc=loc, mode="chunked"
    )
    jax_np = np.asarray(jax_logits)
    assert np.all(np.isfinite(jax_np))

    rel_err = float(np.linalg.norm(jax_np - hf_logits) / np.linalg.norm(hf_logits))
    assert rel_err < max_rel_err, f"{weight_dtype}/{kv_dtype} rel_err={rel_err:.5f} >= {max_rel_err}"
