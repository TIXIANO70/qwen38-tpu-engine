"""qwen38-tpu-engine: Pure-text JAX + Pallas/Mosaic inference engine for Qwen/Qwen3.8-27B."""

from engine.config import Cfg, LocalCfg

__version__ = "0.1.0"
__all__ = ["Cfg", "LocalCfg", "__version__"]
