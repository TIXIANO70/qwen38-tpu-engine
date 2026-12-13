"""qwen38-tpu-engine: Pure-text JAX + Pallas/Mosaic inference engine for Qwen/Qwen3.8-27B."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AOTDiskCache": ("engine.aot", "AOTDiskCache"),
    "engine_context": ("engine.aot", "engine_context"),
    "Cfg": ("engine.config", "Cfg"),
    "LocalCfg": ("engine.config", "LocalCfg"),
    "STRIP_PATTERNS": ("engine.config", "STRIP_PATTERNS"),
    "strip_prompt_noise": ("engine.config", "strip_prompt_noise"),
    "DeviceSampler": ("engine.engine", "DeviceSampler"),
    "Qwen38Engine": ("engine.engine", "Qwen38Engine"),
    "MtpPolicy": ("engine.scheduler", "MtpPolicy"),
    "QueueFullError": ("engine.scheduler", "QueueFullError"),
    "QueueTimeoutError": ("engine.scheduler", "QueueTimeoutError"),
    "Request": ("engine.scheduler", "Request"),
    "Scheduler": ("engine.scheduler", "Scheduler"),
    "SnapStore": ("engine.scheduler", "SnapStore"),
    "free_gb_chip0": ("engine.scheduler", "free_gb_chip0"),
}

__all__ = [
    "AOTDiskCache",
    "Cfg",
    "DeviceSampler",
    "LocalCfg",
    "MtpPolicy",
    "QueueFullError",
    "QueueTimeoutError",
    "Qwen38Engine",
    "Request",
    "STRIP_PATTERNS",
    "Scheduler",
    "SnapStore",
    "__version__",
    "engine_context",
    "free_gb_chip0",
    "strip_prompt_noise",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
