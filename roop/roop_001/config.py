"""Typed model configuration shared by training, generation, and evaluation."""

from dataclasses import dataclass
from pathlib import Path
import tomllib


_BUILTIN_CONFIGS = {"tiny": "tiny", "140": "140", "intiny": "140", "540": "540"}


@dataclass(frozen=True)
class RoopConfig:
    vocab_size: int = 32768
    d_model: int = 1536
    n_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 128
    d_ff: int = 4096
    prelude_layers: int = 3
    recurrent_layers: int = 12
    coda_layers: int = 3
    default_loops: int = 4
    max_loops: int = 8
    modulation_rank: int = 32
    controller_dim: int = 576
    attention_window: int = 512
    memory_dim: int = 1536
    memory_hidden_dim: int = 4096
    memory_chunk_size: int = 128
    rope_base: float = 10000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    linear_bias: bool = False
    enable_modulation: bool = True
    enable_memory: bool = True
    memory_backprop_chunks: int = 0
    model_name: str = "TeleNeuron Roop 001"

    def __post_init__(self) -> None:
        dimensions = (
            self.vocab_size, self.d_model, self.n_heads, self.n_kv_heads,
            self.head_dim, self.d_ff, self.recurrent_layers, self.default_loops,
            self.controller_dim, self.attention_window, self.memory_dim,
            self.memory_hidden_dim, self.memory_chunk_size,
        )
        if min(dimensions) < 1:
            raise ValueError("Model dimensions, recurrence, and window sizes must be positive")
        if not 1 <= self.default_loops <= self.max_loops <= 8:
            raise ValueError("Require 1 <= default_loops <= max_loops <= 8")
        if self.d_model != self.n_heads * self.head_dim or self.head_dim % 2:
            raise ValueError("d_model must equal n_heads * head_dim with even head_dim")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if min(self.prelude_layers, self.coda_layers, self.modulation_rank, self.memory_backprop_chunks) < 0:
            raise ValueError("Layer counts, modulation rank, and truncation interval cannot be negative")
        if self.enable_modulation and self.modulation_rank == 0:
            raise ValueError("Modulation requires nonzero modulation_rank")
        if self.memory_backprop_chunks == 1:
            raise ValueError("Memory backpropagation must span at least two chunks or be untruncated")
        if self.rope_base <= 1 or self.rms_norm_eps <= 0:
            raise ValueError("Require rope_base > 1 and rms_norm_eps > 0")

    @property
    def physical_layers(self) -> int:
        return self.prelude_layers + self.recurrent_layers + self.coda_layers

    def depth(self, loops: int) -> int:
        return self.prelude_layers + loops * self.recurrent_layers + self.coda_layers


def default_path(name: str) -> Path:
    name = name.lower()
    if name not in _BUILTIN_CONFIGS:
        raise ValueError(f"Unknown built-in configuration: {name}")
    return Path(__file__).with_name("configs") / f"roop_001_{_BUILTIN_CONFIGS[name]}.toml"


def load_config(path: str | Path) -> RoopConfig:
    config_path = default_path(path) if isinstance(path, str) and path.lower() in _BUILTIN_CONFIGS else Path(path)
    with config_path.open("rb") as stream:
        return RoopConfig(**tomllib.load(stream))
