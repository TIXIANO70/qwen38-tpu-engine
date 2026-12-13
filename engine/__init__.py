"""qwen38-tpu-engine: Pure-text JAX + Pallas/Mosaic inference engine for Qwen/Qwen3.8-27B."""

from engine.aot import AOTDiskCache, engine_context
from engine.config import Cfg, LocalCfg
from engine.engine import DeviceSampler, Qwen38Engine
from engine.scheduler import (
    MtpPolicy,
    QueueFullError,
    QueueTimeoutError,
    Request,
    Scheduler,
    SnapStore,
    free_gb_chip0,
)

__version__ = "0.1.0"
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
    "Scheduler",
    "SnapStore",
    "__version__",
    "engine_context",
    "free_gb_chip0",
]
