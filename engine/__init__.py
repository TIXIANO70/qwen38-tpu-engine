"""qwen38-tpu-engine: Pure-text JAX + Pallas/Mosaic inference engine for Qwen/Qwen3.8-27B."""

from engine.config import Cfg, LocalCfg
from engine.engine import DeviceSampler, Qwen38Engine

__version__ = "0.1.0"
__all__ = ["Cfg", "DeviceSampler", "LocalCfg", "Qwen38Engine", "__version__"]
