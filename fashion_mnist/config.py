"""Explicit experiment configuration, shared by the notebook and CLI."""

import math
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CNN_CHANNELS = 32


@dataclass(frozen=True)
class Config:
    data_dir: str = "notebooks/data"
    run_dir: str = "outputs/fashion-mnist-mlp"
    seed: int = 42
    val_fraction: float = 0.1
    batch_size: int = 128
    eval_batch_size: int = 512
    num_workers: int = 0
    hidden_dim: int = 256
    dropout: float = 0.2
    augment: bool = False
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 100
    patience: int = 3
    min_delta: float = 0.0
    deterministic: bool = True
    architecture: str = "mlp"
    cnn_channels: int | None = None  # On resume, inherit the saved first-layer width.

    def __post_init__(self) -> None:
        if self.architecture not in {"mlp", "cnn"}:
            raise ValueError("architecture must be 'mlp' or 'cnn'")
        if self.cnn_channels is not None and self.cnn_channels < 1:
            raise ValueError("cnn_channels must be positive")
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        for name in (
            "batch_size",
            "eval_batch_size",
            "hidden_dim",
            "epochs",
            "patience",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.num_workers < 0 or not 0 <= self.seed < 2**32:
            raise ValueError("num_workers must be >= 0; seed must be in [0, 2**32)")
        for name in ("lr", "weight_decay", "min_delta"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (name == "lr" and value == 0):
                raise ValueError(f"invalid {name}: {value}")

    @property
    def output(self) -> Path:
        return Path(self.run_dir)
