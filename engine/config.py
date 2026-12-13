"""Immutable model and runtime configuration for qwen38-tpu-engine."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

VALID_KV_DTYPES = frozenset({"bf16", "int8"})
VALID_WEIGHT_DTYPES = frozenset({"bf16", "w8a16"})
VALID_GDN_BACKENDS = frozenset({"xla", "pallas"})
VALID_GDN_CHUNK_PRECS = frozenset({"highest", "default"})
VALID_GDN_REC_PRECS = frozenset({"f32", "bf16"})


@dataclass(frozen=True)
class LocalCfg:
    """Per-chip local geometry derived from a validated (Cfg, n_kv, n_rep) pair."""

    n_kv: int
    n_rep: int
    tp_size: int
    hidden_size: int
    intermediate_size_local: int
    vocab_size_local: int
    num_superblocks: int
    gdn_per_block: int
    rms_norm_eps: float
    # Full Gated Attention local dimensions
    h_q_local: int
    h_kv_local: int
    q_per_kv_local: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    # Gated DeltaNet local dimensions
    h_qk_local: int
    h_v_local: int
    gqa_gdn: int
    hd_gdn: int
    conv_k: int
    c_qkv_local: int
    # Runtime & MTP knobs
    max_len: int
    kv_block: int
    snap_chunk: int
    kv_dtype: str
    weight_dtype: str
    gdn_backend: str
    gdn_chunk_prec: str
    gdn_rec_prec: str
    num_nextn_predict_layers: int
    mtp_rope_offset: int
    mtp_h_post_norm: bool
    mtp_recur_post_norm: bool


@dataclass(frozen=True)
class Cfg:
    """Immutable configuration for Qwen/Qwen3.8-27B (Qwen3_5ForConditionalGeneration).

    Defaults match the production 27B checkpoint on Kaggle TPU v5e-8.
    All computation modules must derive dimensions from Cfg / LocalCfg without
    hardcoding production constants.
    """

    # Backbone dimensions
    hidden_size: int = 5120
    intermediate_size: int = 17408
    vocab_size: int = 248320
    tie_word_embeddings: bool = False
    num_hidden_layers: int = 64
    full_attention_interval: int = 4
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6

    # Full Gated Attention
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0

    # Gated DeltaNet (GDN)
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    # Native Multi-Token Prediction (MTP)
    num_nextn_predict_layers: int = 1
    mtp_rope_offset: int = 0
    mtp_h_post_norm: bool = True
    mtp_recur_post_norm: bool = True

    # Runtime / Memory / Precision knobs
    max_len: int = 262144
    kv_block: int = 1024
    snap_chunk: int = 8192
    kv_dtype: str = "bf16"
    weight_dtype: str = "bf16"
    quant_min_size: int = 1 << 20
    gdn_backend: str = "xla"
    gdn_chunk_prec: str = "highest"
    gdn_rec_prec: str = "f32"

    def __post_init__(self) -> None:
        self._validate_backbone()
        self._validate_attention_and_gdn()
        self._validate_runtime()

    def _validate_backbone(self) -> None:
        if self.hidden_size <= 0 or self.intermediate_size <= 0 or self.vocab_size <= 0:
            raise ValueError("hidden_size, intermediate_size, and vocab_size must be positive")
        if self.full_attention_interval < 2:
            raise ValueError(f"full_attention_interval must be >= 2, got {self.full_attention_interval}")
        if self.num_hidden_layers <= 0 or self.num_hidden_layers % self.full_attention_interval != 0:
            raise ValueError(
                f"num_hidden_layers ({self.num_hidden_layers}) must be a positive multiple of "
                f"full_attention_interval ({self.full_attention_interval})"
            )
        if self.max_position_embeddings <= 0:
            raise ValueError(f"max_position_embeddings must be positive, got {self.max_position_embeddings}")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be finite and positive, got {self.rms_norm_eps}")
        if self.num_nextn_predict_layers not in (0, 1):
            raise ValueError(
                f"num_nextn_predict_layers must be 0 or 1 in v1, got {self.num_nextn_predict_layers}"
            )
        if self.mtp_rope_offset not in (0, 1):
            raise ValueError(f"mtp_rope_offset must be 0 or 1, got {self.mtp_rope_offset}")

    def _validate_attention_and_gdn(self) -> None:
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.head_dim <= 0 or self.head_dim % 4 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be a positive multiple of 4")
        if not math.isfinite(self.partial_rotary_factor) or not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError(f"partial_rotary_factor must be in (0, 1], got {self.partial_rotary_factor}")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be finite and positive, got {self.rope_theta}")
        rotary = int(round(self.head_dim * self.partial_rotary_factor))
        if rotary <= 0 or rotary > self.head_dim or rotary % 2 != 0:
            raise ValueError(
                f"rotary_dim ({rotary}) derived from head_dim={self.head_dim} and "
                f"partial_rotary_factor={self.partial_rotary_factor} must be an even integer in (0, head_dim]"
            )
        if self.linear_num_key_heads <= 0 or self.linear_num_value_heads <= 0:
            raise ValueError("linear_num_key_heads and linear_num_value_heads must be positive")
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError(
                f"linear_num_value_heads ({self.linear_num_value_heads}) must be divisible by "
                f"linear_num_key_heads ({self.linear_num_key_heads})"
            )
        if self.linear_key_head_dim != self.linear_value_head_dim or self.linear_key_head_dim <= 0:
            raise ValueError(
                f"linear_key_head_dim ({self.linear_key_head_dim}) must equal positive "
                f"linear_value_head_dim ({self.linear_value_head_dim})"
            )
        if self.linear_conv_kernel_dim < 2:
            raise ValueError(f"linear_conv_kernel_dim must be >= 2, got {self.linear_conv_kernel_dim}")

    def _validate_runtime(self) -> None:
        if self.max_len <= 0 or self.max_len > self.max_position_embeddings:
            raise ValueError(
                f"max_len ({self.max_len}) must be in (0, max_position_embeddings={self.max_position_embeddings}]"
            )
        if self.kv_block <= 0 or self.max_len % self.kv_block != 0:
            raise ValueError(f"max_len ({self.max_len}) must be a positive multiple of kv_block ({self.kv_block})")
        if self.snap_chunk <= 0 or self.max_len % self.snap_chunk != 0:
            raise ValueError(f"max_len ({self.max_len}) must be a positive multiple of snap_chunk ({self.snap_chunk})")
        if self.kv_dtype not in VALID_KV_DTYPES:
            raise ValueError(f"kv_dtype must be one of {sorted(VALID_KV_DTYPES)}, got {self.kv_dtype!r}")
        if self.weight_dtype not in VALID_WEIGHT_DTYPES:
            raise ValueError(f"weight_dtype must be one of {sorted(VALID_WEIGHT_DTYPES)}, got {self.weight_dtype!r}")
        if self.quant_min_size < 0:
            raise ValueError(f"quant_min_size must be >= 0, got {self.quant_min_size}")
        if self.gdn_backend not in VALID_GDN_BACKENDS:
            raise ValueError(f"gdn_backend must be one of {sorted(VALID_GDN_BACKENDS)}, got {self.gdn_backend!r}")
        if self.gdn_chunk_prec not in VALID_GDN_CHUNK_PRECS:
            raise ValueError(
                f"gdn_chunk_prec must be one of {sorted(VALID_GDN_CHUNK_PRECS)}, got {self.gdn_chunk_prec!r}"
            )
        if self.gdn_rec_prec not in VALID_GDN_REC_PRECS:
            raise ValueError(
                f"gdn_rec_prec must be one of {sorted(VALID_GDN_REC_PRECS)}, got {self.gdn_rec_prec!r}"
            )

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def num_superblocks(self) -> int:
        return self.num_hidden_layers // self.full_attention_interval

    @property
    def gdn_per_block(self) -> int:
        return self.full_attention_interval - 1

    @property
    def num_full_layers(self) -> int:
        return self.num_superblocks

    @property
    def num_gdn_layers(self) -> int:
        return self.num_superblocks * self.gdn_per_block

    @property
    def gdn_qkv_dim(self) -> int:
        return (2 * self.linear_num_key_heads + self.linear_num_value_heads) * self.linear_key_head_dim

    @property
    def gdn_v_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def gdn_gqa_ratio(self) -> int:
        return self.linear_num_value_heads // self.linear_num_key_heads

    @property
    def full_q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def full_kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    def is_full_layer(self, layer_idx: int) -> bool:
        """Return True if layer_idx is a Full Gated Attention layer."""
        if not 0 <= layer_idx < self.num_hidden_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_hidden_layers})")
        return (layer_idx + 1) % self.full_attention_interval == 0

    def with_overrides(self, **kwargs: Any) -> Cfg:
        """Return a new Cfg with selected fields replaced."""
        return replace(self, **kwargs)

    @classmethod
    def from_hf_config(cls, path_or_dict: str | Path | Mapping[str, Any], **overrides: Any) -> Cfg:
        """Construct Cfg from a HuggingFace config.json path, directory, or parsed dict.

        Reads text hyperparameters from config["text_config"] when present (multimodal
        Qwen3_5ForConditionalGeneration checkpoints), falling back to root keys for
        text-only / synthetic configs.
        """
        if isinstance(path_or_dict, (str, Path)):
            cfg_path = Path(path_or_dict)
            if cfg_path.is_dir():
                cfg_path = cfg_path / "config.json"
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, Mapping):
                raise ValueError(f"Expected JSON object in {cfg_path}, got {type(loaded).__name__}")
            raw = dict(loaded)
        elif isinstance(path_or_dict, Mapping):
            raw = dict(path_or_dict)
        else:
            raise TypeError(f"Expected path or mapping, got {type(path_or_dict).__name__}")

        def _pick(*values: Any, default: Any) -> Any:
            for val in values:
                if val is not None:
                    return val
            return default

        tc = dict(raw["text_config"]) if isinstance(raw.get("text_config"), Mapping) else raw
        rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        if not isinstance(rope, Mapping):
            rope = {}

        num_layers = int(_pick(tc.get("num_hidden_layers"), default=cls.num_hidden_layers))
        full_interval = int(_pick(tc.get("full_attention_interval"), default=cls.full_attention_interval))
        layer_types = tc.get("layer_types")
        if layer_types is not None:
            expected = [
                "full_attention" if (i + 1) % full_interval == 0 else "linear_attention"
                for i in range(num_layers)
            ]
            if list(layer_types) != expected:
                raise ValueError(
                    "layer_types does not match homogeneous (3x linear_attention + 1x full_attention) "
                    f"superblocks for full_attention_interval={full_interval}: got {list(layer_types)[:8]}..."
                )

        max_pos = int(_pick(tc.get("max_position_embeddings"), default=cls.max_position_embeddings))
        max_len_raw = overrides.pop("max_len", None)
        max_len = int(max_pos if max_len_raw is None else max_len_raw)
        kv_block_raw = overrides.pop("kv_block", None)
        kv_block = int(math.gcd(cls.kv_block, max_len) if kv_block_raw is None else kv_block_raw)
        snap_chunk_raw = overrides.pop("snap_chunk", None)
        snap_chunk = int(math.gcd(cls.snap_chunk, max_len) if snap_chunk_raw is None else snap_chunk_raw)

        mtp_layers = _pick(
            tc.get("mtp_num_hidden_layers"),
            tc.get("num_nextn_predict_layers"),
            raw.get("mtp_num_hidden_layers"),
            raw.get("num_nextn_predict_layers"),
            default=cls.num_nextn_predict_layers,
        )

        params: dict[str, Any] = {
            "hidden_size": int(_pick(tc.get("hidden_size"), default=cls.hidden_size)),
            "intermediate_size": int(_pick(tc.get("intermediate_size"), default=cls.intermediate_size)),
            "vocab_size": int(_pick(tc.get("vocab_size"), default=cls.vocab_size)),
            "tie_word_embeddings": bool(
                _pick(tc.get("tie_word_embeddings"), raw.get("tie_word_embeddings"), default=False)
            ),
            "num_hidden_layers": num_layers,
            "full_attention_interval": full_interval,
            "max_position_embeddings": max_pos,
            "rms_norm_eps": float(_pick(tc.get("rms_norm_eps"), default=cls.rms_norm_eps)),
            "num_attention_heads": int(_pick(tc.get("num_attention_heads"), default=cls.num_attention_heads)),
            "num_key_value_heads": int(_pick(tc.get("num_key_value_heads"), default=cls.num_key_value_heads)),
            "head_dim": int(_pick(tc.get("head_dim"), default=cls.head_dim)),
            "partial_rotary_factor": float(
                _pick(
                    rope.get("partial_rotary_factor"),
                    tc.get("partial_rotary_factor"),
                    default=cls.partial_rotary_factor,
                )
            ),
            "rope_theta": float(
                _pick(rope.get("rope_theta"), tc.get("rope_theta"), default=cls.rope_theta)
            ),
            "linear_num_key_heads": int(_pick(tc.get("linear_num_key_heads"), default=cls.linear_num_key_heads)),
            "linear_num_value_heads": int(_pick(tc.get("linear_num_value_heads"), default=cls.linear_num_value_heads)),
            "linear_key_head_dim": int(_pick(tc.get("linear_key_head_dim"), default=cls.linear_key_head_dim)),
            "linear_value_head_dim": int(_pick(tc.get("linear_value_head_dim"), default=cls.linear_value_head_dim)),
            "linear_conv_kernel_dim": int(_pick(tc.get("linear_conv_kernel_dim"), default=cls.linear_conv_kernel_dim)),
            "num_nextn_predict_layers": int(mtp_layers),
            "max_len": max_len,
            "kv_block": kv_block,
            "snap_chunk": snap_chunk,
        }
        params.update(overrides)
        return cls(**params)

    def validate_for_mesh(self, n_kv: int, n_rep: int) -> None:
        """Validate exact divisibility of all sharded dimensions on a 2D (n_kv, n_rep) mesh."""
        if n_kv <= 0 or n_rep <= 0:
            raise ValueError(f"Mesh dimensions (n_kv={n_kv}, n_rep={n_rep}) must be positive")
        tp = n_kv * n_rep
        checks = [
            ("vocab_size", self.vocab_size, tp),
            ("hidden_size", self.hidden_size, tp),
            ("intermediate_size", self.intermediate_size, tp),
            ("num_attention_heads", self.num_attention_heads, tp),
            ("num_key_value_heads", self.num_key_value_heads, n_kv),
            ("linear_num_key_heads", self.linear_num_key_heads, tp),
            ("linear_num_value_heads", self.linear_num_value_heads, tp),
        ]
        for name, value, divisor in checks:
            if value % divisor != 0:
                raise ValueError(
                    f"{name} ({value}) must be divisible by {divisor} for mesh (n_kv={n_kv}, n_rep={n_rep})"
                )
        h_q_local = self.num_attention_heads // tp
        h_kv_local = self.num_key_value_heads // n_kv
        if h_q_local % h_kv_local != 0:
            raise ValueError(
                f"Local Q heads ({h_q_local}) must be divisible by local KV heads ({h_kv_local}) "
                f"for mesh (n_kv={n_kv}, n_rep={n_rep})"
            )

    def local(self, n_kv: int = 4, n_rep: int = 2) -> LocalCfg:
        """Return validated per-chip local geometry for a 2D (n_kv, n_rep) mesh."""
        self.validate_for_mesh(n_kv, n_rep)
        tp = n_kv * n_rep
        h_q_local = self.num_attention_heads // tp
        h_kv_local = self.num_key_value_heads // n_kv
        h_qk_local = self.linear_num_key_heads // tp
        h_v_local = self.linear_num_value_heads // tp
        hd_gdn = self.linear_key_head_dim
        return LocalCfg(
            n_kv=n_kv,
            n_rep=n_rep,
            tp_size=tp,
            hidden_size=self.hidden_size,
            intermediate_size_local=self.intermediate_size // tp,
            vocab_size_local=self.vocab_size // tp,
            num_superblocks=self.num_superblocks,
            gdn_per_block=self.gdn_per_block,
            rms_norm_eps=self.rms_norm_eps,
            h_q_local=h_q_local,
            h_kv_local=h_kv_local,
            q_per_kv_local=h_q_local // h_kv_local,
            head_dim=self.head_dim,
            rotary_dim=self.rotary_dim,
            rope_theta=self.rope_theta,
            h_qk_local=h_qk_local,
            h_v_local=h_v_local,
            gqa_gdn=h_v_local // h_qk_local,
            hd_gdn=hd_gdn,
            conv_k=self.linear_conv_kernel_dim,
            c_qkv_local=(2 * h_qk_local + h_v_local) * hd_gdn,
            max_len=self.max_len,
            kv_block=self.kv_block,
            snap_chunk=self.snap_chunk,
            kv_dtype=self.kv_dtype,
            weight_dtype=self.weight_dtype,
            gdn_backend=self.gdn_backend,
            gdn_chunk_prec=self.gdn_chunk_prec,
            gdn_rec_prec=self.gdn_rec_prec,
            num_nextn_predict_layers=self.num_nextn_predict_layers,
            mtp_rope_offset=self.mtp_rope_offset,
            mtp_h_post_norm=self.mtp_h_post_norm,
            mtp_recur_post_norm=self.mtp_recur_post_norm,
        )


# Linear-time (ReDoS-free) patterns for Claude Code volatile headers/reminders.
# Kept in pure-stdlib `engine/config.py` so `server/parsers.py` stays JAX-free.
_TOTAL_TOKENS_RE: re.Pattern[str] = re.compile(r"<total_tokens>[^<]*</total_tokens>")
_BILLING_HEADER_RE: re.Pattern[str] = re.compile(r"x-anthropic-billing-header:[^\n]*\n?")
STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (_TOTAL_TOKENS_RE, _BILLING_HEADER_RE)


def _strip_total_tokens_linear(text: str) -> str:
    """Remove `<total_tokens>...</total_tokens>` and surrounding whitespace in strict O(N) time."""
    if "<total_tokens>" not in text:
        return text
    n = len(text)
    spans: list[tuple[int, int]] = []
    for m in _TOTAL_TOKENS_RE.finditer(text):
        s, e = m.start(), m.end()
        while s > 0 and text[s - 1].isspace():
            s -= 1
        while e < n and text[e].isspace():
            e += 1
        if spans and s <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], e))
        else:
            spans.append((s, e))
    if not spans:
        return text
    parts: list[str] = []
    cur = 0
    for s, e in spans:
        if cur < s:
            parts.append(text[cur:s])
        cur = e
    if cur < n:
        parts.append(text[cur:])
    return "".join(parts)


def strip_prompt_noise(text: str) -> str:
    """Strip volatile Claude Code headers/reminders in O(N) time to preserve KV prefix caching."""
    text = _strip_total_tokens_linear(text)
    if "x-anthropic-billing-header:" in text:
        text = _BILLING_HEADER_RE.sub("", text)
    return text


__all__ = [
    "Cfg",
    "LocalCfg",
    "STRIP_PATTERNS",
    "VALID_GDN_BACKENDS",
    "VALID_GDN_CHUNK_PRECS",
    "VALID_GDN_REC_PRECS",
    "VALID_KV_DTYPES",
    "VALID_WEIGHT_DTYPES",
    "strip_prompt_noise",
]
