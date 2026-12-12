"""Pure-Python mmap SafeTensors streaming loader and per-chip weight permutations.

Zero PyTorch or third-party safetensors dependency: parses SafeTensors headers
directly over mmap, copies tensors before closing mmaps (preventing BufferError),
skips vision tower weights (model.visual.*), applies verified per-chip GDN and
Full Attention permutations, quantizes W8A16 per layer on host, and streams each
superblock directly onto its target 2D ("kv", "rep") mesh sharding.
"""

from __future__ import annotations

import json
import mmap
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jax
import ml_dtypes
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from engine.config import Cfg
from engine.quant8 import eligible, expand_specs, quantize_host_1d, scale_axis

_SAFETENSORS_DTYPES: dict[str, np.dtype[Any]] = {
    "BF16": np.dtype(ml_dtypes.bfloat16),
    "F32": np.dtype(np.float32),
    "F16": np.dtype(np.float16),
    "I64": np.dtype(np.int64),
    "I32": np.dtype(np.int32),
    "I16": np.dtype(np.int16),
    "I8": np.dtype(np.int8),
    "U8": np.dtype(np.uint8),
}

_TP_AXIS = ("kv", "rep")


class SafeTensorsMmap:
    """Minimal read-only SafeTensors reader supporting sharded index.json or single files."""

    def __init__(self, path: str | Path) -> None:
        self._root = Path(path)
        self._files: dict[Path, Any] = {}
        self._mmaps: dict[Path, mmap.mmap] = {}
        self._headers: dict[Path, tuple[int, dict[str, Any]]] = {}
        self._weight_map: dict[str, Path] = {}
        self._lock = threading.Lock()
        self._closed = False
        self._discover()

    def _discover(self) -> None:
        if self._root.is_file():
            self._open_shard(self._root)
            _, header = self._headers[self._root]
            for name in header:
                if name != "__metadata__":
                    self._weight_map[name] = self._root
            return

        if not self._root.is_dir():
            raise FileNotFoundError(f"Checkpoint path does not exist: {self._root}")

        index_path = self._root / "model.safetensors.index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid or empty weight_map in {index_path}")
            for tensor_name, rel_file in weight_map.items():
                shard_path = self._root / rel_file
                if not shard_path.is_file():
                    raise FileNotFoundError(f"Missing shard referenced by index: {shard_path}")
                self._weight_map[tensor_name] = shard_path
            return

        single_path = self._root / "model.safetensors"
        if single_path.is_file():
            self._open_shard(single_path)
            _, header = self._headers[single_path]
            for name in header:
                if name != "__metadata__":
                    self._weight_map[name] = single_path
            return

        shards = sorted(self._root.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {self._root}")
        for shard_path in shards:
            self._open_shard(shard_path)
            _, header = self._headers[shard_path]
            for name in header:
                if name != "__metadata__":
                    self._weight_map[name] = shard_path

    def _open_shard(self, shard_path: Path) -> tuple[mmap.mmap, int, dict[str, Any]]:
        with self._lock:
            if self._closed:
                raise RuntimeError("SafeTensorsMmap reader is already closed")
            if shard_path in self._mmaps:
                data_base, header = self._headers[shard_path]
                return self._mmaps[shard_path], data_base, header

            fh = shard_path.open("rb")
            try:
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            except Exception:
                fh.close()
                raise

            try:
                if len(mm) < 8:
                    raise ValueError(f"Truncated SafeTensors file (<8 bytes): {shard_path}")
                (header_len,) = struct.unpack("<Q", mm[:8])
                data_base = 8 + header_len
                if header_len == 0 or data_base > len(mm):
                    raise ValueError(f"Invalid SafeTensors header length {header_len} in {shard_path}")
                header = json.loads(mm[8:data_base].decode("utf-8"))
                if not isinstance(header, dict):
                    raise ValueError(f"SafeTensors header must be a JSON object in {shard_path}")
            except Exception:
                mm.close()
                fh.close()
                raise

            self._files[shard_path] = fh
            self._mmaps[shard_path] = mm
            self._headers[shard_path] = (data_base, header)
            return mm, data_base, header

    def keys(self) -> set[str]:
        """Return all tensor names available in the checkpoint."""
        return set(self._weight_map.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._weight_map

    def read_tensor(self, name: str) -> np.ndarray:
        """Read and return an owned NumPy copy of the named tensor.

        Always copies out of the mmap buffer so closing the reader never raises BufferError.
        """
        if name not in self._weight_map:
            raise KeyError(f"Tensor not found in checkpoint: {name}")
        shard_path = self._weight_map[name]
        mm, data_base, header = self._open_shard(shard_path)
        meta = header.get(name)
        if not isinstance(meta, dict):
            raise KeyError(f"Tensor {name} missing from header of {shard_path}")

        dtype_str = meta["dtype"]
        if dtype_str not in _SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported SafeTensors dtype {dtype_str!r} for {name}")
        dt = _SAFETENSORS_DTYPES[dtype_str]
        shape = tuple(int(d) for d in meta["shape"])
        start, end = meta["data_offsets"]
        n_bytes = int(end) - int(start)
        expected_bytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        if start < 0 or end < start or data_base + end > len(mm):
            raise ValueError(f"Out-of-bounds data_offsets {(start, end)} for {name} in {shard_path}")
        if n_bytes != expected_bytes:
            raise ValueError(
                f"Byte length mismatch for {name}: offsets give {n_bytes}, shape {shape} * {dt} expects {expected_bytes}"
            )
        if n_bytes == 0:
            return np.empty(shape, dtype=dt)

        view = np.frombuffer(mm, dtype=dt, count=int(np.prod(shape, dtype=np.int64)), offset=data_base + start)
        # Materialize an owned copy immediately so no buffer pointer lingers on mm.
        return np.array(view.reshape(shape), copy=True)

    def close(self) -> None:
        """Close all open mmap views and file handles cleanly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            errors: list[Exception] = []
            for _, mm in list(self._mmaps.items()):
                try:
                    mm.close()
                except Exception as exc:
                    errors.append(exc)
            self._mmaps.clear()
            for _, fh in list(self._files.items()):
                try:
                    fh.close()
                except Exception as exc:
                    errors.append(exc)
            self._files.clear()
            self._headers.clear()
        if errors:
            raise errors[0]

    def __enter__(self) -> SafeTensorsMmap:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _gdn_qkv_channel_slices(cfg: Cfg, tp_size: int) -> tuple[int, int, int, int, int]:
    if cfg.linear_num_key_heads % tp_size != 0 or cfg.linear_num_value_heads % tp_size != 0:
        raise ValueError(
            f"GDN heads (H_qk={cfg.linear_num_key_heads}, H_v={cfg.linear_num_value_heads}) "
            f"must be divisible by tp_size={tp_size}"
        )
    hd = cfg.linear_key_head_dim
    q_dim = cfg.linear_num_key_heads * hd
    k_dim = cfg.linear_num_key_heads * hd
    v_dim = cfg.linear_num_value_heads * hd
    return q_dim, k_dim, v_dim, (cfg.linear_num_key_heads // tp_size) * hd, (cfg.linear_num_value_heads // tp_size) * hd


def _permute_gdn_channels_axis0(arr: np.ndarray, cfg: Cfg, tp_size: int) -> np.ndarray:
    """Permute channel axis 0 from global [Q_all, K_all, V_all] to per-chip [Q[r], K[r], V[r]]."""
    q_dim, k_dim, v_dim, q_local, v_local = _gdn_qkv_channel_slices(cfg, tp_size)
    total = q_dim + k_dim + v_dim
    if arr.shape[0] != total:
        raise ValueError(f"Expected channel axis 0 of size {total}, got shape {arr.shape}")
    tail = arr.shape[1:]
    q = arr[:q_dim].reshape(tp_size, q_local, *tail)
    k = arr[q_dim : q_dim + k_dim].reshape(tp_size, q_local, *tail)
    v = arr[q_dim + k_dim :].reshape(tp_size, v_local, *tail)
    return np.concatenate([q, k, v], axis=1).reshape(total, *tail)


def permute_gdn_qkv(w_qkv_hf: np.ndarray, cfg: Cfg, tp_size: int) -> np.ndarray:
    """Permute HF linear_attn.in_proj_qkv.weight [C_qkv, D] -> per-chip [D, C_qkv] bf16."""
    arr = np.asarray(w_qkv_hf)
    if arr.ndim != 2 or arr.shape != (cfg.gdn_qkv_dim, cfg.hidden_size):
        raise ValueError(
            f"Expected in_proj_qkv shape {(cfg.gdn_qkv_dim, cfg.hidden_size)}, got {arr.shape}"
        )
    perm = _permute_gdn_channels_axis0(arr, cfg, tp_size)
    return np.ascontiguousarray(perm.T.astype(ml_dtypes.bfloat16))


def permute_gdn_conv1d(w_conv_hf: np.ndarray, cfg: Cfg, tp_size: int) -> np.ndarray:
    """Squeeze HF linear_attn.conv1d.weight [C_qkv, 1, K] -> per-chip [K, C_qkv] fp32."""
    arr = np.asarray(w_conv_hf)
    if arr.ndim == 3:
        if arr.shape[1] != 1:
            raise ValueError(f"Expected depthwise conv1d axis 1 == 1, got shape {arr.shape}")
        arr = arr[:, 0, :]
    if arr.ndim != 2 or arr.shape != (cfg.gdn_qkv_dim, cfg.linear_conv_kernel_dim):
        raise ValueError(
            f"Expected conv1d shape {(cfg.gdn_qkv_dim, cfg.linear_conv_kernel_dim)} "
            f"(or with singleton axis 1), got {w_conv_hf.shape}"
        )
    perm = _permute_gdn_channels_axis0(arr, cfg, tp_size)
    return np.ascontiguousarray(perm.T.astype(np.float32))


def fuse_and_permute_ba(
    w_b_hf: np.ndarray | None,
    w_a_hf: np.ndarray | None,
    cfg: Cfg,
    tp_size: int,
    *,
    w_ba_hf: np.ndarray | None = None,
) -> np.ndarray:
    """Fuse and permute in_proj_b [H_v, D] + in_proj_a [H_v, D] (or pre-fused [2*H_v, D])
    into per-chip interleaved [b[r], a[r]] of shape [2 * H_v, D] in bf16 (used with dot_t).
    """
    h_v = cfg.linear_num_value_heads
    d_model = cfg.hidden_size
    if h_v % tp_size != 0:
        raise ValueError(f"linear_num_value_heads ({h_v}) must be divisible by tp_size ({tp_size})")

    if w_ba_hf is not None:
        if w_b_hf is not None or w_a_hf is not None:
            raise ValueError("Provide either (w_b_hf, w_a_hf) or w_ba_hf, not both")
        ba = np.asarray(w_ba_hf)
        if ba.shape != (2 * h_v, d_model):
            raise ValueError(f"Expected pre-fused in_proj_ba shape {(2 * h_v, d_model)}, got {ba.shape}")
        b_arr = ba[:h_v]
        a_arr = ba[h_v:]
    else:
        if w_b_hf is None or w_a_hf is None:
            raise ValueError("Both w_b_hf and w_a_hf are required when w_ba_hf is None")
        b_arr = np.asarray(w_b_hf)
        a_arr = np.asarray(w_a_hf)
        if b_arr.shape != (h_v, d_model) or a_arr.shape != (h_v, d_model):
            raise ValueError(
                f"Expected in_proj_b and in_proj_a shapes {(h_v, d_model)}, got {b_arr.shape} and {a_arr.shape}"
            )

    h_v_local = h_v // tp_size
    b_chips = b_arr.reshape(tp_size, h_v_local, d_model)
    a_chips = a_arr.reshape(tp_size, h_v_local, d_model)
    fused = np.concatenate([b_chips, a_chips], axis=1).reshape(2 * h_v, d_model)
    return np.ascontiguousarray(fused.astype(ml_dtypes.bfloat16))


def normalize_q_proj(
    w_q_hf: np.ndarray,
    cfg: Cfg,
    *,
    layout: str = "head_interleaved",
) -> np.ndarray:
    """Normalize HF self_attn.q_proj.weight [2 * H_q * d_h, D] -> [D, 2 * H_q * d_h] bf16.

    Output channels are guaranteed to follow (H_q, 2, d_h) order so sharding axis 1 across TP
    chips yields (H_q_local, 2, d_h) with (q, gate) adjacent per head.

    Args:
        w_q_hf: HF weight of shape (2 * H_q * d_h, D).
        cfg: Model configuration.
        layout: Source channel order: "head_interleaved" for (H_q, 2, d_h) (standard Qwen3.5/3.8)
            or "split_qg" for (2, H_q, d_h).
    """
    arr = np.asarray(w_q_hf)
    expected = (2 * cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size)
    if arr.shape != expected:
        raise ValueError(f"Expected q_proj shape {expected}, got {arr.shape}")
    if layout == "head_interleaved":
        norm = arr
    elif layout == "split_qg":
        norm = (
            arr.reshape(2, cfg.num_attention_heads, cfg.head_dim, cfg.hidden_size)
            .transpose(1, 0, 2, 3)
            .reshape(expected)
        )
    else:
        raise ValueError(f"Unknown q_proj layout {layout!r}; expected 'head_interleaved' or 'split_qg'")
    return np.ascontiguousarray(norm.T.astype(ml_dtypes.bfloat16))


def _gdn_layer_specs() -> dict[str, P]:
    return {
        "ln1": P(),
        "ln2": P(),
        "in_proj_qkv": P(None, _TP_AXIS),
        "conv1d": P(None, _TP_AXIS),
        "in_proj_z": P(None, _TP_AXIS),
        "in_proj_ba": P(_TP_AXIS, None),
        "A_log": P(_TP_AXIS),
        "dt_bias": P(_TP_AXIS),
        "gdn_norm": P(),
        "out_proj": P(_TP_AXIS, None),
        "gate_proj": P(None, _TP_AXIS),
        "up_proj": P(None, _TP_AXIS),
        "down_proj": P(_TP_AXIS, None),
    }


def _full_layer_specs() -> dict[str, P]:
    return {
        "ln1": P(),
        "ln2": P(),
        "q_proj": P(None, _TP_AXIS),
        "k_proj": P(None, "kv"),
        "v_proj": P(None, "kv"),
        "o_proj": P(_TP_AXIS, None),
        "q_norm": P(),
        "k_norm": P(),
        "gate_proj": P(None, _TP_AXIS),
        "up_proj": P(None, _TP_AXIS),
        "down_proj": P(_TP_AXIS, None),
    }


def param_specs(cfg: Cfg, *, has_mtp: bool | None = None) -> dict[str, Any]:
    """Return the canonical PartitionSpec PyTree for unquantized model parameters."""
    if has_mtp is None:
        has_mtp = cfg.num_nextn_predict_layers > 0
    blocks = [
        {
            "gdn": [_gdn_layer_specs() for _ in range(cfg.gdn_per_block)],
            "full": _full_layer_specs(),
        }
        for _ in range(cfg.num_superblocks)
    ]
    mtp_spec: dict[str, Any] | None = None
    if has_mtp:
        mtp_spec = {
            "pre_fc_norm_embedding": P(),
            "pre_fc_norm_hidden": P(),
            "fc": P(None, _TP_AXIS),
            "norm": P(),
            "layer": _full_layer_specs(),
        }
    return {
        "embed": P(_TP_AXIS, None),
        "blocks": blocks,
        "norm": P(),
        "lm_head": P(_TP_AXIS, None),
        "mtp": mtp_spec,
    }


def _detect_backbone_prefix(keys: set[str]) -> str:
    for prefix in ("model.language_model.", "model.", "language_model."):
        if f"{prefix}embed_tokens.weight" in keys:
            return prefix
    raise KeyError(
        "Could not locate embed_tokens.weight under 'model.language_model.', 'model.', or 'language_model.'"
    )


def _as_bf16_t(arr: np.ndarray, expected_hf_shape: tuple[int, int], name: str) -> np.ndarray:
    if arr.shape != expected_hf_shape:
        raise ValueError(f"Expected {name} HF shape {expected_hf_shape}, got {arr.shape}")
    return np.ascontiguousarray(arr.T.astype(ml_dtypes.bfloat16))


def _as_fp32_1d(arr: np.ndarray, expected_len: int, name: str) -> np.ndarray:
    if arr.shape != (expected_len,):
        raise ValueError(f"Expected {name} shape {(expected_len,)}, got {arr.shape}")
    return np.ascontiguousarray(arr.astype(np.float32))


def _maybe_quantize_leaf(
    key: str,
    arr: np.ndarray,
    spec: P,
    cfg: Cfg,
) -> tuple[np.ndarray | dict[str, np.ndarray], P | dict[str, P]]:
    if cfg.weight_dtype == "w8a16" and eligible(key, arr, spec, min_size=cfg.quant_min_size):
        qnode = quantize_host_1d(arr, axis=scale_axis(spec))
        return qnode, expand_specs(qnode, spec)
    return arr, spec


def _place_array(arr: np.ndarray, spec: P, mesh: Mesh | None) -> Any:
    if mesh is None:
        return arr
    sharding = NamedSharding(mesh, spec)
    return jax.make_array_from_callback(arr.shape, sharding, lambda idx: arr[idx])


def _place_tree(tree: Any, spec_tree: Any, mesh: Mesh | None) -> Any:
    if mesh is None:
        return tree
    if tree is None:
        return None
    if isinstance(tree, dict) and isinstance(spec_tree, dict):
        return {k: _place_tree(tree[k], spec_tree[k], mesh) for k in tree}
    if isinstance(tree, list) and isinstance(spec_tree, list):
        return [_place_tree(a, b, mesh) for a, b in zip(tree, spec_tree, strict=True)]
    return _place_array(tree, spec_tree, mesh)


def _finalize_dict(
    raw_dict: dict[str, np.ndarray],
    spec_dict: dict[str, P],
    cfg: Cfg,
    mesh: Mesh | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    out_p: dict[str, Any] = {}
    out_s: dict[str, Any] = {}
    for k, arr in raw_dict.items():
        node, node_spec = _maybe_quantize_leaf(k, arr, spec_dict[k], cfg)
        out_p[k] = _place_tree(node, node_spec, mesh)
        out_s[k] = node_spec
    if mesh is not None:
        jax.block_until_ready(out_p)
    return out_p, out_s


def _load_mlp_raw(reader: SafeTensorsMmap, layer_prefix: str, cfg: Cfg) -> dict[str, np.ndarray]:
    d_model = cfg.hidden_size
    inter = cfg.intermediate_size
    return {
        "gate_proj": _as_bf16_t(
            reader.read_tensor(f"{layer_prefix}mlp.gate_proj.weight"), (inter, d_model), "gate_proj"
        ),
        "up_proj": _as_bf16_t(
            reader.read_tensor(f"{layer_prefix}mlp.up_proj.weight"), (inter, d_model), "up_proj"
        ),
        "down_proj": _as_bf16_t(
            reader.read_tensor(f"{layer_prefix}mlp.down_proj.weight"), (d_model, inter), "down_proj"
        ),
    }


def _load_gdn_layer(
    reader: SafeTensorsMmap,
    layer_prefix: str,
    cfg: Cfg,
    tp_size: int,
    mesh: Mesh | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    d_model = cfg.hidden_size
    v_dim = cfg.gdn_v_dim
    la = f"{layer_prefix}linear_attn."

    ba_key = f"{la}in_proj_ba.weight"
    if ba_key in reader:
        in_proj_ba = fuse_and_permute_ba(None, None, cfg, tp_size, w_ba_hf=reader.read_tensor(ba_key))
    else:
        in_proj_ba = fuse_and_permute_ba(
            reader.read_tensor(f"{la}in_proj_b.weight"),
            reader.read_tensor(f"{la}in_proj_a.weight"),
            cfg,
            tp_size,
        )

    raw = {
        "ln1": _as_fp32_1d(reader.read_tensor(f"{layer_prefix}input_layernorm.weight"), d_model, "ln1"),
        "ln2": _as_fp32_1d(reader.read_tensor(f"{layer_prefix}post_attention_layernorm.weight"), d_model, "ln2"),
        "in_proj_qkv": permute_gdn_qkv(reader.read_tensor(f"{la}in_proj_qkv.weight"), cfg, tp_size),
        "conv1d": permute_gdn_conv1d(reader.read_tensor(f"{la}conv1d.weight"), cfg, tp_size),
        "in_proj_z": _as_bf16_t(reader.read_tensor(f"{la}in_proj_z.weight"), (v_dim, d_model), "in_proj_z"),
        "in_proj_ba": in_proj_ba,
        "A_log": _as_fp32_1d(reader.read_tensor(f"{la}A_log"), cfg.linear_num_value_heads, "A_log"),
        "dt_bias": _as_fp32_1d(reader.read_tensor(f"{la}dt_bias"), cfg.linear_num_value_heads, "dt_bias"),
        "gdn_norm": _as_fp32_1d(reader.read_tensor(f"{la}norm.weight"), cfg.linear_value_head_dim, "gdn_norm"),
        "out_proj": _as_bf16_t(reader.read_tensor(f"{la}out_proj.weight"), (d_model, v_dim), "out_proj"),
        **_load_mlp_raw(reader, layer_prefix, cfg),
    }
    return _finalize_dict(raw, _gdn_layer_specs(), cfg, mesh)


def _load_full_layer(
    reader: SafeTensorsMmap,
    layer_prefix: str,
    cfg: Cfg,
    mesh: Mesh | None,
    q_proj_layout: str = "head_interleaved",
) -> tuple[dict[str, Any], dict[str, Any]]:
    d_model = cfg.hidden_size
    q_dim = cfg.full_q_dim
    kv_dim = cfg.full_kv_dim
    sa = f"{layer_prefix}self_attn."

    raw = {
        "ln1": _as_fp32_1d(reader.read_tensor(f"{layer_prefix}input_layernorm.weight"), d_model, "ln1"),
        "ln2": _as_fp32_1d(reader.read_tensor(f"{layer_prefix}post_attention_layernorm.weight"), d_model, "ln2"),
        "q_proj": normalize_q_proj(reader.read_tensor(f"{sa}q_proj.weight"), cfg, layout=q_proj_layout),
        "k_proj": _as_bf16_t(reader.read_tensor(f"{sa}k_proj.weight"), (kv_dim, d_model), "k_proj"),
        "v_proj": _as_bf16_t(reader.read_tensor(f"{sa}v_proj.weight"), (kv_dim, d_model), "v_proj"),
        "o_proj": _as_bf16_t(reader.read_tensor(f"{sa}o_proj.weight"), (d_model, q_dim), "o_proj"),
        "q_norm": _as_fp32_1d(reader.read_tensor(f"{sa}q_norm.weight"), cfg.head_dim, "q_norm"),
        "k_norm": _as_fp32_1d(reader.read_tensor(f"{sa}k_norm.weight"), cfg.head_dim, "k_norm"),
        **_load_mlp_raw(reader, layer_prefix, cfg),
    }
    return _finalize_dict(raw, _full_layer_specs(), cfg, mesh)


def _load_superblock(
    reader: SafeTensorsMmap,
    prefix: str,
    block_idx: int,
    cfg: Cfg,
    tp_size: int,
    mesh: Mesh | None,
    q_proj_layout: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    base = block_idx * cfg.full_attention_interval
    gdn_params: list[dict[str, Any]] = []
    gdn_specs: list[dict[str, Any]] = []
    for offset in range(cfg.gdn_per_block):
        lp = f"{prefix}layers.{base + offset}."
        p_layer, s_layer = _load_gdn_layer(reader, lp, cfg, tp_size, mesh)
        gdn_params.append(p_layer)
        gdn_specs.append(s_layer)

    full_lp = f"{prefix}layers.{base + cfg.gdn_per_block}."
    full_p, full_s = _load_full_layer(reader, full_lp, cfg, mesh, q_proj_layout=q_proj_layout)
    return {"gdn": gdn_params, "full": full_p}, {"gdn": gdn_specs, "full": full_s}


def load_weights(
    checkpoint_path: str | Path,
    cfg: Cfg,
    *,
    mesh: Mesh | None = None,
    tp_size: int | None = None,
    max_workers: int = 4,
    q_proj_layout: str = "head_interleaved",
    load_mtp: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stream weights from a SafeTensors checkpoint into the canonical superblock PyTree.

    Automatically ignores model.visual.* weights (text-only v1), quantizes eligible 2D
    matrices to 1D-scaled W8A16 when cfg.weight_dtype == "w8a16", and places each superblock
    directly onto the target 2D ("kv", "rep") mesh without chip-0 staging spikes.

    Returns:
        (params, specs) where specs matches the exact structure of params (including q8 dicts).
    """
    if mesh is not None:
        n_kv = int(mesh.shape["kv"])
        n_rep = int(mesh.shape["rep"])
        cfg.validate_for_mesh(n_kv, n_rep)
        eff_tp = n_kv * n_rep
        if tp_size is not None and tp_size != eff_tp:
            raise ValueError(f"tp_size ({tp_size}) disagrees with mesh size ({eff_tp})")
    else:
        eff_tp = 1 if tp_size is None else int(tp_size)
        if eff_tp <= 0:
            raise ValueError(f"tp_size must be positive, got {eff_tp}")

    with SafeTensorsMmap(checkpoint_path) as reader:
        keys = reader.keys()
        prefix = _detect_backbone_prefix(keys)

        # Streaming embed, final norm, and lm_head
        embed_raw = reader.read_tensor(f"{prefix}embed_tokens.weight")
        if embed_raw.shape != (cfg.vocab_size, cfg.hidden_size):
            raise ValueError(
                f"Expected embed shape {(cfg.vocab_size, cfg.hidden_size)}, got {embed_raw.shape}"
            )
        embed_np = np.ascontiguousarray(embed_raw.astype(ml_dtypes.bfloat16))
        norm_np = _as_fp32_1d(reader.read_tensor(f"{prefix}norm.weight"), cfg.hidden_size, "norm")

        if "lm_head.weight" in keys:
            lm_raw = reader.read_tensor("lm_head.weight")
            if lm_raw.shape != (cfg.vocab_size, cfg.hidden_size):
                raise ValueError(
                    f"Expected lm_head shape {(cfg.vocab_size, cfg.hidden_size)}, got {lm_raw.shape}"
                )
            lm_np = np.ascontiguousarray(lm_raw.astype(ml_dtypes.bfloat16))
        elif cfg.tie_word_embeddings:
            lm_np = embed_np.copy()
        else:
            raise KeyError("Missing lm_head.weight with tie_word_embeddings=False")

        embed_spec = P(_TP_AXIS, None)
        norm_spec = P()
        lm_spec = P(_TP_AXIS, None)

        embed = _place_array(embed_np, embed_spec, mesh)
        norm = _place_array(norm_np, norm_spec, mesh)
        lm_head = _place_array(lm_np, lm_spec, mesh)
        if mesh is not None:
            jax.block_until_ready((embed, norm, lm_head))
        del embed_raw, embed_np, norm_np, lm_np

        # Stream superblocks with bounded host concurrency (each worker reads + quantizes + places)
        blocks_p: list[dict[str, Any]] = [None] * cfg.num_superblocks  # type: ignore[list-item]
        blocks_s: list[dict[str, Any]] = [None] * cfg.num_superblocks  # type: ignore[list-item]

        workers = max(1, min(int(max_workers), cfg.num_superblocks))
        if workers == 1:
            for b in range(cfg.num_superblocks):
                blocks_p[b], blocks_s[b] = _load_superblock(
                    reader, prefix, b, cfg, eff_tp, mesh, q_proj_layout
                )
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(
                        _load_superblock, reader, prefix, b, cfg, eff_tp, mesh, q_proj_layout
                    ): b
                    for b in range(cfg.num_superblocks)
                }
                for fut, b in futs.items():
                    blocks_p[b], blocks_s[b] = fut.result()

        # Optional native MTP head (mtp.layers.0 + mtp.fc + norms)
        has_mtp = load_mtp and cfg.num_nextn_predict_layers > 0 and "mtp.fc.weight" in keys
        mtp_p: dict[str, Any] | None = None
        mtp_s: dict[str, Any] | None = None
        if has_mtp:
            d_model = cfg.hidden_size
            mtp_top_raw = {
                "pre_fc_norm_embedding": _as_fp32_1d(
                    reader.read_tensor("mtp.pre_fc_norm_embedding.weight"),
                    d_model,
                    "mtp.pre_fc_norm_embedding",
                ),
                "pre_fc_norm_hidden": _as_fp32_1d(
                    reader.read_tensor("mtp.pre_fc_norm_hidden.weight"),
                    d_model,
                    "mtp.pre_fc_norm_hidden",
                ),
                "fc": _as_bf16_t(reader.read_tensor("mtp.fc.weight"), (d_model, 2 * d_model), "mtp.fc"),
                "norm": _as_fp32_1d(
                    reader.read_tensor("mtp.norm.weight")
                    if "mtp.norm.weight" in keys
                    else reader.read_tensor(f"{prefix}norm.weight"),
                    d_model,
                    "mtp.norm",
                ),
            }
            mtp_top_spec = {
                "pre_fc_norm_embedding": P(),
                "pre_fc_norm_hidden": P(),
                "fc": P(None, _TP_AXIS),
                "norm": P(),
            }
            mtp_p, mtp_s = _finalize_dict(mtp_top_raw, mtp_top_spec, cfg, mesh)
            mtp_layer_p, mtp_layer_s = _load_full_layer(
                reader, "mtp.layers.0.", cfg, mesh, q_proj_layout=q_proj_layout
            )
            mtp_p["layer"] = mtp_layer_p
            mtp_s["layer"] = mtp_layer_s

    params = {
        "embed": embed,
        "blocks": blocks_p,
        "norm": norm,
        "lm_head": lm_head,
        "mtp": mtp_p,
    }
    specs = {
        "embed": embed_spec,
        "blocks": blocks_s,
        "norm": norm_spec,
        "lm_head": lm_spec,
        "mtp": mtp_s,
    }
    return params, specs


def init_random_params(
    cfg: Cfg,
    *,
    seed: int = 0,
    mesh: Mesh | None = None,
    has_mtp: bool | None = None,
    scale: float = 0.02,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate deterministic random parameters matching load_weights() layout and specs."""
    if has_mtp is None:
        has_mtp = cfg.num_nextn_predict_layers > 0
    if mesh is not None:
        cfg.validate_for_mesh(int(mesh.shape["kv"]), int(mesh.shape["rep"]))

    rng = np.random.default_rng(seed)
    d = cfg.hidden_size
    inter = cfg.intermediate_size

    def _bf16(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * scale).astype(ml_dtypes.bfloat16)

    def _norm_zero(n: int) -> np.ndarray:
        # Perturbed around 0.0 so rmsnorm_zero (1.0 + w) bugs cannot hide behind w == 0.
        return (rng.standard_normal((n,)).astype(np.float32) * 0.1).astype(np.float32)

    def _norm_one(n: int) -> np.ndarray:
        # Perturbed around 1.0 so gdn_rmsnorm_gated (w * norm * silu) bugs cannot hide behind w == 1.
        return (1.0 + rng.standard_normal((n,)).astype(np.float32) * 0.1).astype(np.float32)

    def _make_gdn() -> tuple[dict[str, Any], dict[str, Any]]:
        raw = {
            "ln1": _norm_zero(d),
            "ln2": _norm_zero(d),
            "in_proj_qkv": _bf16((d, cfg.gdn_qkv_dim)),
            "conv1d": (rng.standard_normal((cfg.linear_conv_kernel_dim, cfg.gdn_qkv_dim)).astype(np.float32) * 0.25),
            "in_proj_z": _bf16((d, cfg.gdn_v_dim)),
            "in_proj_ba": _bf16((2 * cfg.linear_num_value_heads, d)),
            "A_log": (rng.standard_normal((cfg.linear_num_value_heads,)).astype(np.float32) * 0.3 - 1.0),
            "dt_bias": (rng.standard_normal((cfg.linear_num_value_heads,)).astype(np.float32) * 0.2),
            "gdn_norm": _norm_one(cfg.linear_value_head_dim),
            "out_proj": _bf16((cfg.gdn_v_dim, d)),
            "gate_proj": _bf16((d, inter)),
            "up_proj": _bf16((d, inter)),
            "down_proj": _bf16((inter, d)),
        }
        return _finalize_dict(raw, _gdn_layer_specs(), cfg, mesh)

    def _make_full() -> tuple[dict[str, Any], dict[str, Any]]:
        raw = {
            "ln1": _norm_zero(d),
            "ln2": _norm_zero(d),
            "q_proj": _bf16((d, 2 * cfg.full_q_dim)),
            "k_proj": _bf16((d, cfg.full_kv_dim)),
            "v_proj": _bf16((d, cfg.full_kv_dim)),
            "o_proj": _bf16((cfg.full_q_dim, d)),
            "q_norm": _norm_zero(cfg.head_dim),
            "k_norm": _norm_zero(cfg.head_dim),
            "gate_proj": _bf16((d, inter)),
            "up_proj": _bf16((d, inter)),
            "down_proj": _bf16((inter, d)),
        }
        return _finalize_dict(raw, _full_layer_specs(), cfg, mesh)

    embed_spec = P(_TP_AXIS, None)
    norm_spec = P()
    lm_spec = P(_TP_AXIS, None)
    embed = _place_array(_bf16((cfg.vocab_size, d)), embed_spec, mesh)
    norm = _place_array(_norm_zero(d), norm_spec, mesh)
    lm_head = _place_array(_bf16((cfg.vocab_size, d)), lm_spec, mesh)

    blocks_p: list[dict[str, Any]] = []
    blocks_s: list[dict[str, Any]] = []
    for _ in range(cfg.num_superblocks):
        gp, gs = [], []
        for _ in range(cfg.gdn_per_block):
            lp, ls = _make_gdn()
            gp.append(lp)
            gs.append(ls)
        fp, fs = _make_full()
        blocks_p.append({"gdn": gp, "full": fp})
        blocks_s.append({"gdn": gs, "full": fs})

    mtp_p: dict[str, Any] | None = None
    mtp_s: dict[str, Any] | None = None
    if has_mtp:
        mtp_top_raw = {
            "pre_fc_norm_embedding": _norm_zero(d),
            "pre_fc_norm_hidden": _norm_zero(d),
            "fc": _bf16((2 * d, d)),
            "norm": _norm_zero(d),
        }
        mtp_top_spec = {
            "pre_fc_norm_embedding": P(),
            "pre_fc_norm_hidden": P(),
            "fc": P(None, _TP_AXIS),
            "norm": P(),
        }
        mtp_p, mtp_s = _finalize_dict(mtp_top_raw, mtp_top_spec, cfg, mesh)
        mtp_p["layer"], mtp_s["layer"] = _make_full()

    params = {
        "embed": embed,
        "blocks": blocks_p,
        "norm": norm,
        "lm_head": lm_head,
        "mtp": mtp_p,
    }
    specs = {
        "embed": embed_spec,
        "blocks": blocks_s,
        "norm": norm_spec,
        "lm_head": lm_spec,
        "mtp": mtp_s,
    }
    return params, specs
