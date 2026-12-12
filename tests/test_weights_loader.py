"""Phase 1 unit tests: Cfg, 1D-scaled W8A16 quantization, SafeTensors mmap, and permutations."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from engine.config import Cfg
from engine.quant8 import (
    SKIP_KEYS,
    count_bytes,
    eligible,
    expand_specs,
    is_q8,
    linear,
    quantize_host_1d,
    quantize_tree_host,
    scale_axis,
)
from engine.weights import (
    SafeTensorsMmap,
    fuse_and_permute_ba,
    init_random_params,
    load_weights,
    normalize_q_proj,
    param_specs,
    permute_gdn_conv1d,
    permute_gdn_qkv,
)

_DTYPE_TO_ST = {
    np.dtype(ml_dtypes.bfloat16): "BF16",
    np.dtype(np.float32): "F32",
    np.dtype(np.float16): "F16",
    np.dtype(np.int32): "I32",
    np.dtype(np.int8): "I8",
}


def _mini_cfg(**overrides: Any) -> Cfg:
    base: dict[str, Any] = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "vocab_size": 256,
        "tie_word_embeddings": False,
        "num_hidden_layers": 4,
        "full_attention_interval": 4,
        "max_position_embeddings": 256,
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
        "max_len": 256,
        "kv_block": 64,
        "snap_chunk": 64,
    }
    base.update(overrides)
    return Cfg(**base)


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        contig = np.ascontiguousarray(arr)
        raw = contig.tobytes()
        st_dtype = _DTYPE_TO_ST[np.dtype(contig.dtype)]
        header[name] = {
            "dtype": st_dtype,
            "shape": list(contig.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for chunk in chunks:
            fh.write(chunk)


def _build_hf_tensors(
    cfg: Cfg,
    *,
    prefix: str = "model.language_model.",
    fused_ba: bool = False,
    include_visual: bool = True,
    include_mtp: bool = True,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = cfg.hidden_size
    inter = cfg.intermediate_size
    tensors: dict[str, np.ndarray] = {}

    def _bf16(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * 0.05).astype(ml_dtypes.bfloat16)

    def _f32(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * 0.1).astype(np.float32)

    def _f16(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * 0.05).astype(np.float16)

    tensors[f"{prefix}embed_tokens.weight"] = _bf16((cfg.vocab_size, d))
    tensors[f"{prefix}norm.weight"] = _f32((d,))
    tensors["lm_head.weight"] = _bf16((cfg.vocab_size, d))

    if include_visual:
        tensors["model.visual.patch_embed.proj.weight"] = _bf16((16, 3, 2, 2))
        tensors["model.visual.blocks.0.norm1.weight"] = _f32((16,))

    for i in range(cfg.num_hidden_layers):
        lp = f"{prefix}layers.{i}."
        tensors[f"{lp}input_layernorm.weight"] = _f32((d,))
        tensors[f"{lp}post_attention_layernorm.weight"] = _f32((d,))
        # Mix F16 on layer 0 MLP to verify F16 -> BF16 loader dispatch
        w_fn = _f16 if i == 0 else _bf16
        tensors[f"{lp}mlp.gate_proj.weight"] = w_fn((inter, d))
        tensors[f"{lp}mlp.up_proj.weight"] = _bf16((inter, d))
        tensors[f"{lp}mlp.down_proj.weight"] = _bf16((d, inter))

        if cfg.is_full_layer(i):
            sa = f"{lp}self_attn."
            tensors[f"{sa}q_proj.weight"] = _bf16((2 * cfg.full_q_dim, d))
            tensors[f"{sa}k_proj.weight"] = _bf16((cfg.full_kv_dim, d))
            tensors[f"{sa}v_proj.weight"] = _bf16((cfg.full_kv_dim, d))
            tensors[f"{sa}o_proj.weight"] = _bf16((d, cfg.full_q_dim))
            tensors[f"{sa}q_norm.weight"] = _f32((cfg.head_dim,))
            tensors[f"{sa}k_norm.weight"] = _f32((cfg.head_dim,))
        else:
            la = f"{lp}linear_attn."
            tensors[f"{la}in_proj_qkv.weight"] = _bf16((cfg.gdn_qkv_dim, d))
            tensors[f"{la}conv1d.weight"] = _bf16((cfg.gdn_qkv_dim, 1, cfg.linear_conv_kernel_dim))
            tensors[f"{la}in_proj_z.weight"] = _bf16((cfg.gdn_v_dim, d))
            if fused_ba:
                tensors[f"{la}in_proj_ba.weight"] = _bf16((2 * cfg.linear_num_value_heads, d))
            else:
                tensors[f"{la}in_proj_b.weight"] = _bf16((cfg.linear_num_value_heads, d))
                tensors[f"{la}in_proj_a.weight"] = _bf16((cfg.linear_num_value_heads, d))
            tensors[f"{la}A_log"] = _f32((cfg.linear_num_value_heads,))
            tensors[f"{la}dt_bias"] = _f32((cfg.linear_num_value_heads,))
            tensors[f"{la}norm.weight"] = (1.0 + _f32((cfg.linear_value_head_dim,))).astype(np.float32)
            tensors[f"{la}out_proj.weight"] = _bf16((d, cfg.gdn_v_dim))

    if include_mtp and cfg.num_nextn_predict_layers > 0:
        tensors["mtp.pre_fc_norm_embedding.weight"] = _f32((d,))
        tensors["mtp.pre_fc_norm_hidden.weight"] = _f32((d,))
        tensors["mtp.fc.weight"] = _bf16((d, 2 * d))
        tensors["mtp.norm.weight"] = _f32((d,))
        lp = "mtp.layers.0."
        tensors[f"{lp}input_layernorm.weight"] = _f32((d,))
        tensors[f"{lp}post_attention_layernorm.weight"] = _f32((d,))
        tensors[f"{lp}self_attn.q_proj.weight"] = _bf16((2 * cfg.full_q_dim, d))
        tensors[f"{lp}self_attn.k_proj.weight"] = _bf16((cfg.full_kv_dim, d))
        tensors[f"{lp}self_attn.v_proj.weight"] = _bf16((cfg.full_kv_dim, d))
        tensors[f"{lp}self_attn.o_proj.weight"] = _bf16((d, cfg.full_q_dim))
        tensors[f"{lp}self_attn.q_norm.weight"] = _f32((cfg.head_dim,))
        tensors[f"{lp}self_attn.k_norm.weight"] = _f32((cfg.head_dim,))
        tensors[f"{lp}mlp.gate_proj.weight"] = _bf16((inter, d))
        tensors[f"{lp}mlp.up_proj.weight"] = _bf16((inter, d))
        tensors[f"{lp}mlp.down_proj.weight"] = _bf16((d, inter))

    return tensors


# ---------------------------------------------------------------------------
# 1. Cfg & LocalCfg tests
# ---------------------------------------------------------------------------


def test_cfg_production_defaults_and_local_mesh() -> None:
    cfg = Cfg()
    assert cfg.num_superblocks == 16
    assert cfg.gdn_per_block == 3
    assert cfg.num_gdn_layers == 48
    assert cfg.num_full_layers == 16
    assert cfg.rotary_dim == 64
    assert cfg.gdn_qkv_dim == 10240
    assert cfg.gdn_v_dim == 6144
    assert cfg.full_q_dim == 6144
    assert cfg.full_kv_dim == 1024

    loc = cfg.local(n_kv=4, n_rep=2)
    assert loc.tp_size == 8
    assert loc.h_q_local == 3
    assert loc.h_kv_local == 1
    assert loc.q_per_kv_local == 3
    assert loc.h_qk_local == 2
    assert loc.h_v_local == 6
    assert loc.gqa_gdn == 3
    assert loc.c_qkv_local == 1280
    assert loc.intermediate_size_local == 2176
    assert loc.vocab_size_local == 31040


def test_cfg_from_hf_config_multimodal_and_validation(tmp_path: Path) -> None:
    hf_json = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "vision_config": {"depth": 27, "hidden_size": 1152},
        "text_config": {
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "vocab_size": 248320,
            "tie_word_embeddings": False,
            "num_hidden_layers": 8,
            "full_attention_interval": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0},
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mtp_num_hidden_layers": 1,
        },
    }
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(hf_json), encoding="utf-8")

    cfg = Cfg.from_hf_config(tmp_path, max_len=16384, weight_dtype="w8a16", kv_dtype="int8")
    assert cfg.num_hidden_layers == 8
    assert cfg.num_superblocks == 2
    assert cfg.max_len == 16384
    assert cfg.weight_dtype == "w8a16"
    assert cfg.kv_dtype == "int8"

    # Reject non-homogeneous layer_types
    bad_json = json.loads(json.dumps(hf_json))
    bad_json["text_config"]["layer_types"][0] = "full_attention"
    with pytest.raises(ValueError, match="layer_types"):
        Cfg.from_hf_config(bad_json)

    # Reject non-divisible mesh
    with pytest.raises(ValueError, match="divisible"):
        cfg.validate_for_mesh(n_kv=3, n_rep=2)


# ---------------------------------------------------------------------------
# 2. quant8.py tests (1D scales, SKIP_KEYS, min_size, expand_specs, linear)
# ---------------------------------------------------------------------------


def test_quant8_1d_scales_and_linear_accuracy() -> None:
    rng = np.random.default_rng(7)
    x = jnp.asarray(rng.standard_normal((5, 64)).astype(np.float32), dtype=jnp.bfloat16)
    w = rng.standard_normal((64, 96)).astype(np.float32) * 0.5
    # Include an all-zero column and row to test zero-absmax stability
    w[:, 0] = 0.0
    w[0, :] = 0.0

    q_col = quantize_host_1d(w, axis=1)
    assert is_q8(q_col)
    assert q_col["q"].dtype == np.int8 and q_col["q"].shape == (64, 96)
    assert q_col["s_col"].dtype == np.float32 and q_col["s_col"].shape == (96,)
    assert q_col["s_col"].ndim == 1

    q_row = quantize_host_1d(w, axis=0)
    assert is_q8(q_row)
    assert q_row["q"].dtype == np.int8 and q_row["q"].shape == (64, 96)
    assert q_row["s_row"].dtype == np.float32 and q_row["s_row"].shape == (64,)
    assert q_row["s_row"].ndim == 1

    ref = jnp.matmul(x.astype(jnp.float32), jnp.asarray(w, dtype=jnp.float32))
    out_dense = linear(x, jnp.asarray(w, dtype=jnp.bfloat16))
    out_col = linear(x, {"q": jnp.asarray(q_col["q"]), "s_col": jnp.asarray(q_col["s_col"])})
    out_row = linear(x, {"q": jnp.asarray(q_row["q"]), "s_row": jnp.asarray(q_row["s_row"])})

    for out in (out_dense, out_col, out_row):
        assert out.dtype == jnp.bfloat16
        assert jnp.all(jnp.isfinite(out))
        rel_err = float(jnp.linalg.norm(out.astype(jnp.float32) - ref) / jnp.linalg.norm(ref))
        assert rel_err < 1.5e-2


def test_quant8_skip_keys_min_size_and_expand_specs() -> None:
    arr_2d = np.ones((32, 32), dtype=ml_dtypes.bfloat16)
    arr_1d = np.ones((32,), dtype=np.float32)

    for key in SKIP_KEYS:
        assert not eligible(key, arr_2d, P(None, ("kv", "rep")), min_size=0)
    assert not eligible("q_norm", arr_2d, P(), min_size=0)
    assert not eligible("ln1", arr_1d, P(), min_size=0)
    assert not eligible("q_proj", arr_2d, P(None, ("kv", "rep")), min_size=1 << 20)
    assert eligible("q_proj", arr_2d, P(None, ("kv", "rep")), min_size=0)

    # TP=8 spec expansion
    q_col = quantize_host_1d(arr_2d, axis=1)
    q_row = quantize_host_1d(arr_2d, axis=0)
    assert expand_specs(q_col, P(None, ("kv", "rep"))) == {"q": P(None, ("kv", "rep")), "s_col": P(("kv", "rep"))}
    assert expand_specs(q_row, P(("kv", "rep"), None)) == {"q": P(("kv", "rep"), None), "s_row": P(("kv", "rep"))}
    assert scale_axis(P(("kv", "rep"), None)) == 0
    assert scale_axis(P(None, ("kv", "rep"))) == 1

    # TP=1 spec=P() and P(None, None) must NEVER raise IndexError
    assert expand_specs(q_col, P()) == {"q": P(), "s_col": P()}
    assert expand_specs(q_row, P()) == {"q": P(), "s_row": P()}
    assert expand_specs(q_col, P(None, None)) == {"q": P(None, None), "s_col": P()}
    assert expand_specs(q_row, P(None, None)) == {"q": P(None, None), "s_row": P()}

    # Recursive quantize_tree_host + count_bytes
    tree = {"q_proj": arr_2d, "o_proj": arr_2d, "k_proj": arr_2d, "ln1": arr_1d}
    specs = {
        "q_proj": P(None, ("kv", "rep")),
        "o_proj": P(("kv", "rep"), None),
        "k_proj": P(None, "kv"),
        "ln1": P(),
    }
    qtree, qspecs = quantize_tree_host(tree, specs, min_size=0)
    assert is_q8(qtree["q_proj"]) and "s_col" in qtree["q_proj"]
    assert is_q8(qtree["o_proj"]) and "s_row" in qtree["o_proj"]
    assert not is_q8(qtree["k_proj"])
    assert not is_q8(qtree["ln1"])
    assert qspecs["q_proj"] == {"q": P(None, ("kv", "rep")), "s_col": P(("kv", "rep"))}
    assert qspecs["o_proj"] == {"q": P(("kv", "rep"), None), "s_row": P(("kv", "rep"))}
    assert count_bytes(qtree) == (1024 + 32 * 4) * 2 + 1024 * 2 + 32 * 4


# ---------------------------------------------------------------------------
# 3. Exact per-chip permutations (GDN qkv, conv1d, ba, q_proj)
# ---------------------------------------------------------------------------


def test_gdn_qkv_and_conv1d_per_chip_permutations() -> None:
    cfg = _mini_cfg()
    tp = 8
    loc = cfg.local(n_kv=4, n_rep=2)
    hd = cfg.linear_key_head_dim
    q_dim = cfg.linear_num_key_heads * hd
    k_dim = cfg.linear_num_key_heads * hd
    v_dim = cfg.linear_num_value_heads * hd

    # Encode strictly unique, exact-in-bfloat16 channel tags (integers 1..256 scaled by powers of 2)
    q_tag = np.arange(1, q_dim + 1, dtype=np.float32)
    k_tag = -np.arange(1, k_dim + 1, dtype=np.float32)
    v_tag = np.arange(1, v_dim + 1, dtype=np.float32) * 1024.0
    ch_tags = np.concatenate([q_tag, k_tag, v_tag], axis=0)  # [C_qkv]
    assert len(np.unique(ch_tags.astype(ml_dtypes.bfloat16))) == len(ch_tags)

    w_qkv_hf = np.broadcast_to(ch_tags[:, None], (cfg.gdn_qkv_dim, cfg.hidden_size)).astype(ml_dtypes.bfloat16)
    w_qkv = permute_gdn_qkv(w_qkv_hf, cfg, tp)
    assert w_qkv.shape == (cfg.hidden_size, cfg.gdn_qkv_dim)
    assert w_qkv.dtype == np.dtype(ml_dtypes.bfloat16)

    # Same encoding for conv1d [C_qkv, 1, K] with distinct tap offsets (fp32 exact)
    taps = np.arange(cfg.linear_conv_kernel_dim, dtype=np.float32)[None, :] * 0.25
    w_conv_3d = (ch_tags[:, None] + taps)[:, None, :].astype(np.float32)
    w_conv = permute_gdn_conv1d(w_conv_3d, cfg, tp)
    w_conv_from_2d = permute_gdn_conv1d(w_conv_3d[:, 0, :], cfg, tp)
    assert w_conv.shape == (cfg.linear_conv_kernel_dim, cfg.gdn_qkv_dim)
    assert w_conv.dtype == np.float32
    np.testing.assert_array_equal(w_conv, w_conv_from_2d)

    q_loc = loc.h_qk_local * hd
    v_loc = loc.h_v_local * hd
    for r in range(tp):
        c0 = r * loc.c_qkv_local
        c1 = (r + 1) * loc.c_qkv_local
        expected_tags = np.concatenate(
            [
                q_tag[r * q_loc : (r + 1) * q_loc],
                k_tag[r * q_loc : (r + 1) * q_loc],
                v_tag[r * v_loc : (r + 1) * v_loc],
            ]
        )
        np.testing.assert_array_equal(w_qkv[0, c0:c1].astype(np.float32), expected_tags)
        for k_idx in range(cfg.linear_conv_kernel_dim):
            np.testing.assert_array_equal(w_conv[k_idx, c0:c1], expected_tags + k_idx * 0.25)


def test_fuse_and_permute_ba_separate_and_prefused() -> None:
    cfg = _mini_cfg()
    tp = 8
    h_v = cfg.linear_num_value_heads
    h_v_local = h_v // tp

    # Values in [1..132] are 100% exact and unique in bfloat16
    b_tags = np.arange(1, h_v + 1, dtype=np.float32)
    a_tags = np.arange(1, h_v + 1, dtype=np.float32) + 100.0
    w_b = np.broadcast_to(b_tags[:, None], (h_v, cfg.hidden_size)).astype(ml_dtypes.bfloat16)
    w_a = np.broadcast_to(a_tags[:, None], (h_v, cfg.hidden_size)).astype(ml_dtypes.bfloat16)
    w_ba_prefused = np.concatenate([w_b, w_a], axis=0)

    out_sep = fuse_and_permute_ba(w_b, w_a, cfg, tp)
    out_pre = fuse_and_permute_ba(None, None, cfg, tp, w_ba_hf=w_ba_prefused)
    assert out_sep.shape == (2 * h_v, cfg.hidden_size)
    assert out_sep.dtype == np.dtype(ml_dtypes.bfloat16)
    np.testing.assert_array_equal(out_sep, out_pre)

    for r in range(tp):
        r0 = r * 2 * h_v_local
        shard = out_sep[r0 : r0 + 2 * h_v_local, 0].astype(np.float32)
        expected = np.concatenate(
            [b_tags[r * h_v_local : (r + 1) * h_v_local], a_tags[r * h_v_local : (r + 1) * h_v_local]]
        )
        np.testing.assert_array_equal(shard, expected)


def test_normalize_q_proj_both_layouts() -> None:
    cfg = _mini_cfg()
    h_q, d_h, d = cfg.num_attention_heads, cfg.head_dim, cfg.hidden_size
    rng = np.random.default_rng(11)
    q_part = (rng.standard_normal((h_q, d_h, d)).astype(np.float32)).astype(ml_dtypes.bfloat16)
    g_part = (rng.standard_normal((h_q, d_h, d)).astype(np.float32)).astype(ml_dtypes.bfloat16)

    # Layout 1: HF (H_q, 2, d_h, D)
    w_interleaved = np.stack([q_part, g_part], axis=1).reshape(2 * h_q * d_h, d)
    # Layout 2: split (2, H_q, d_h, D)
    w_split = np.stack([q_part, g_part], axis=0).reshape(2 * h_q * d_h, d)

    out1 = normalize_q_proj(w_interleaved, cfg, layout="head_interleaved")
    out2 = normalize_q_proj(w_split, cfg, layout="split_qg")
    assert out1.shape == (d, 2 * h_q * d_h)
    np.testing.assert_array_equal(out1, out2)

    unpacked = out1.T.reshape(h_q, 2, d_h, d)
    np.testing.assert_array_equal(unpacked[:, 0], q_part)
    np.testing.assert_array_equal(unpacked[:, 1], g_part)


# ---------------------------------------------------------------------------
# 4. SafeTensorsMmap streaming, sharded index.json, W8A16 & 8-chip sharding
# ---------------------------------------------------------------------------


def test_safetensors_mmap_clean_close_and_sharded_load(tmp_path: Path) -> None:
    cfg_bf16 = _mini_cfg(weight_dtype="bf16")
    cfg_w8 = _mini_cfg(weight_dtype="w8a16", quant_min_size=0)
    tensors = _build_hf_tensors(cfg_bf16, prefix="model.language_model.", fused_ba=False, include_visual=True)

    # Split across 3 sharded .safetensors files + model.safetensors.index.json
    keys = sorted(tensors.keys())
    shards = [keys[0::3], keys[1::3], keys[2::3]]
    weight_map: dict[str, str] = {}
    for idx, shard_keys in enumerate(shards, start=1):
        fname = f"model-0000{idx}-of-00003.safetensors"
        _write_safetensors(tmp_path / fname, {k: tensors[k] for k in shard_keys})
        for k in shard_keys:
            weight_map[k] = fname
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    # Verify SafeTensorsMmap returns owned arrays and closes cleanly with zero BufferError
    reader = SafeTensorsMmap(tmp_path)
    arr = reader.read_tensor("model.language_model.embed_tokens.weight")
    reader.close()
    assert arr.shape == (cfg_bf16.vocab_size, cfg_bf16.hidden_size)
    arr[0, 0] = ml_dtypes.bfloat16(1.0)  # writable owned copy after close()

    # Load unsharded (host NumPy) in bf16 and w8a16
    p_bf16, s_bf16 = load_weights(tmp_path, cfg_bf16, mesh=None, tp_size=8, max_workers=4)
    assert s_bf16 == param_specs(cfg_bf16, has_mtp=True)
    assert p_bf16["mtp"] is not None
    assert p_bf16["norm"].dtype == np.float32
    assert p_bf16["blocks"][0]["gdn"][0]["conv1d"].dtype == np.float32
    assert p_bf16["blocks"][0]["gdn"][0]["gdn_norm"].dtype == np.float32
    assert p_bf16["blocks"][0]["full"]["q_norm"].dtype == np.float32
    assert p_bf16["blocks"][0]["gdn"][0]["gate_proj"].dtype == np.dtype(ml_dtypes.bfloat16)  # F16 -> BF16

    p_w8, s_w8 = load_weights(tmp_path, cfg_w8, mesh=None, tp_size=8, max_workers=4)
    assert s_w8 == expand_specs(p_w8, param_specs(cfg_w8, has_mtp=True))
    # Verify SKIP_KEYS stayed unquantized
    assert not is_q8(p_w8["embed"])
    assert not is_q8(p_w8["lm_head"])
    assert not is_q8(p_w8["blocks"][0]["full"]["k_proj"])
    assert not is_q8(p_w8["blocks"][0]["full"]["v_proj"])
    assert not is_q8(p_w8["blocks"][0]["gdn"][0]["in_proj_ba"])
    assert not is_q8(p_w8["blocks"][0]["gdn"][0]["conv1d"])
    # Verify eligible 2D matrices were quantized with strictly 1D scales
    assert is_q8(p_w8["blocks"][0]["gdn"][0]["in_proj_qkv"])
    assert p_w8["blocks"][0]["gdn"][0]["in_proj_qkv"]["s_col"].ndim == 1
    assert is_q8(p_w8["blocks"][0]["gdn"][0]["out_proj"])
    assert p_w8["blocks"][0]["gdn"][0]["out_proj"]["s_row"].ndim == 1
    assert is_q8(p_w8["blocks"][0]["full"]["q_proj"])
    assert p_w8["blocks"][0]["full"]["q_proj"]["s_col"].ndim == 1
    assert is_q8(p_w8["blocks"][0]["full"]["o_proj"])
    assert p_w8["blocks"][0]["full"]["o_proj"]["s_row"].ndim == 1
    assert is_q8(p_w8["mtp"]["fc"])
    assert p_w8["mtp"]["fc"]["s_col"].ndim == 1
    assert count_bytes(p_w8) < count_bytes(p_bf16)


def test_single_file_text_only_prefused_ba_and_mesh_placement(tmp_path: Path) -> None:
    cfg = _mini_cfg(weight_dtype="w8a16", quant_min_size=0)
    tensors = _build_hf_tensors(cfg, prefix="model.", fused_ba=True, include_visual=False, include_mtp=False)
    _write_safetensors(tmp_path / "model.safetensors", tensors)

    n_dev = len(jax.devices())
    mesh_shape = (4, 2) if n_dev >= 8 else (1, 1)
    mesh = Mesh(mesh_utils.create_device_mesh(mesh_shape), ("kv", "rep"))

    params, specs = load_weights(tmp_path, cfg, mesh=mesh, max_workers=2)
    assert params["mtp"] is None
    assert specs["mtp"] is None

    # Every placed JAX array must carry the exact NamedSharding(mesh, spec)
    def _check_leaf(arr: Any, sp: Any) -> None:
        if arr is None:
            return
        assert isinstance(arr, jax.Array)
        assert isinstance(arr.sharding, NamedSharding)
        assert arr.sharding.spec == sp

    jax.tree_util.tree_map(_check_leaf, params, specs)

    # Also verify init_random_params produces identical structure and valid sharding
    rparams, rspecs = init_random_params(cfg, seed=123, mesh=mesh, has_mtp=True)
    assert rparams["mtp"] is not None
    jax.tree_util.tree_map(_check_leaf, rparams, rspecs)


@pytest.mark.parity
def test_load_weights_from_real_hf_qwen3_5_state_dict(tmp_path: Path) -> None:
    """Verify Cfg.from_hf_config + load_weights directly ingest a real HF Qwen3_5ForCausalLM."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    hf_cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=False,
    )
    model = Qwen3_5ForCausalLM(hf_cfg)
    tensors = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    _write_safetensors(tmp_path / "model.safetensors", tensors)
    (tmp_path / "config.json").write_text(hf_cfg.to_json_string(), encoding="utf-8")

    cfg = Cfg.from_hf_config(tmp_path, max_len=256, kv_block=64, snap_chunk=64, weight_dtype="w8a16", quant_min_size=0)
    params, specs = load_weights(tmp_path, cfg, mesh=None, tp_size=1)
    assert params["mtp"] is None
    assert len(params["blocks"]) == 1
    assert len(params["blocks"][0]["gdn"]) == 3
    assert is_q8(params["blocks"][0]["gdn"][0]["in_proj_qkv"])
    assert not is_q8(params["blocks"][0]["full"]["k_proj"])
    assert specs == expand_specs(params, param_specs(cfg, has_mtp=False))


# ---------------------------------------------------------------------------
# 5. Hardening & negative-path tests (SEC-001/002, P1-2/4, CAL-001/004/005)
# ---------------------------------------------------------------------------


def test_safetensors_path_traversal_blocked_and_hf_symlink_preserved(tmp_path: Path) -> None:
    # 1. Reject traversal ("../..") and absolute paths in weight_map
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    outside = tmp_path / "secret.safetensors"
    _write_safetensors(outside, {"x": np.ones((2, 2), dtype=np.float32)})

    for bad_rel in ("../secret.safetensors", str(outside), "sub/\x00bad.safetensors"):
        (ckpt / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x": bad_rel}}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Unsafe|Invalid|escapes"):
            SafeTensorsMmap(ckpt)

    # 2. Preserve legitimate HuggingFace Hub symlinks (snapshots/rev/shard -> ../../blobs/sha256)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blob_file = blobs / "deadbeef"
    _write_safetensors(blob_file, {"w": np.arange(4, dtype=np.float32).reshape(2, 2)})
    snap = tmp_path / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "model-00001.safetensors").symlink_to(blob_file)
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001.safetensors"}}), encoding="utf-8"
    )
    with SafeTensorsMmap(snap) as reader:
        np.testing.assert_array_equal(reader.read_tensor("w"), np.arange(4, dtype=np.float32).reshape(2, 2))


def test_safetensors_corrupt_headers_empty_file_overflow_and_post_close(tmp_path: Path) -> None:
    # Empty 0-byte shard
    empty = tmp_path / "empty.safetensors"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="Truncated or empty"):
        SafeTensorsMmap(empty)

    # Oversized header (> 100 MiB) must not leak raw 8-byte integer in error message
    huge = tmp_path / "huge.safetensors"
    huge.write_bytes(struct.pack("<Q", 0x4142434445464748) + b"{}")
    with pytest.raises(ValueError, match="Invalid SafeTensors header size") as exc_info:
        SafeTensorsMmap(huge)
    assert str(0x4142434445464748) not in str(exc_info.value)

    # Negative shape & int64 overflow shape
    for bad_shape in ([-2, -2], [1 << 32, 1 << 32]):
        p = tmp_path / "bad_shape.safetensors"
        hdr = json.dumps({"t": {"dtype": "F32", "shape": bad_shape, "data_offsets": [0, 0]}}).encode("utf-8")
        p.write_bytes(struct.pack("<Q", len(hdr)) + hdr)
        with SafeTensorsMmap(p) as r:
            with pytest.raises(ValueError, match="Invalid tensor shape|Byte length mismatch"):
                r.read_tensor("t")

    # Out-of-bounds data_offsets & read after close
    oob = tmp_path / "oob.safetensors"
    hdr = json.dumps({"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 64]}}).encode("utf-8")
    oob.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8)
    with SafeTensorsMmap(oob) as r:
        with pytest.raises(ValueError, match="Out-of-bounds"):
            r.read_tensor("t")

    good = tmp_path / "good.safetensors"
    _write_safetensors(good, {"t": np.ones((2,), dtype=np.float32)})
    reader = SafeTensorsMmap(good)
    reader.close()
    with pytest.raises(RuntimeError, match="already closed"):
        reader.read_tensor("t")


def test_cfg_null_json_gcd_and_validation_guards(tmp_path: Path) -> None:
    cfg_nulls = {
        "text_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": 256,
            "num_hidden_layers": 4,
            "full_attention_interval": 4,
            "max_position_embeddings": 16384,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rope_parameters": {"partial_rotary_factor": None, "rope_theta": None},
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "mtp_num_hidden_layers": None,
        },
        "tie_word_embeddings": True,
    }
    cfg = Cfg.from_hf_config(cfg_nulls, max_len=12288)
    assert cfg.max_len == 12288
    assert cfg.kv_block == 1024
    assert cfg.snap_chunk == 4096
    assert cfg.tie_word_embeddings is True
    assert cfg.num_nextn_predict_layers == 1

    bad_json = tmp_path / "config.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected JSON object"):
        Cfg.from_hf_config(bad_json)

    with pytest.raises(ValueError, match="num_nextn_predict_layers"):
        _mini_cfg(num_nextn_predict_layers=2)
    with pytest.raises(ValueError, match="rms_norm_eps"):
        _mini_cfg(rms_norm_eps=0.0)
    with pytest.raises(ValueError, match="rope_theta"):
        _mini_cfg(rope_theta=-1.0)


def test_tie_word_embeddings_reuses_handle_and_quant8_3d_tuple(tmp_path: Path) -> None:
    cfg = _mini_cfg(tie_word_embeddings=True)
    tensors = _build_hf_tensors(cfg, prefix="model.", include_visual=False, include_mtp=False)
    del tensors["lm_head.weight"]
    _write_safetensors(tmp_path / "model.safetensors", tensors)
    params, _ = load_weights(tmp_path, cfg, mesh=None, tp_size=1, load_mtp=False)
    assert params["lm_head"] is params["embed"]

    # quant8 linear 3D [B, T, D] + mixed fp32 x W8A16 + tuple expand_specs/count_bytes
    rng = np.random.default_rng(5)
    w = rng.standard_normal((32, 48)).astype(np.float32) * 0.5
    q_col = quantize_host_1d(w, axis=1)
    q_jax = {"q": jnp.asarray(q_col["q"]), "s_col": jnp.asarray(q_col["s_col"])}
    x3d_f32 = jnp.asarray(rng.standard_normal((2, 5, 32)).astype(np.float32))
    out = linear(x3d_f32, q_jax)
    assert out.shape == (2, 5, 48) and out.dtype == jnp.float32
    assert expand_specs((q_col,), (P(None, ("kv", "rep")),)) == ({"q": P(None, ("kv", "rep")), "s_col": P(("kv", "rep"))},)
    assert count_bytes((q_col,)) == q_col["q"].nbytes + q_col["s_col"].nbytes


