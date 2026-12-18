"""Shared hyperparameters for the smartphone activity benchmark."""

import math
from dataclasses import dataclass

ARCHITECTURES = ("rnn", "gru", "transformer", "no_position")


@dataclass(frozen=True)
class Config:
    architecture: str = "rnn"
    epochs: int = 24
    batch_size: int = 64
    seed: int = 32
    lr: float = 0.002
    hidden_dim: int = 24

    def __post_init__(self):
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"choose from {ARCHITECTURES}")
        if min(self.epochs, self.batch_size, self.hidden_dim) < 1 or self.seed < 0:
            raise ValueError("invalid training dimensions or seed")
        if self.architecture in ARCHITECTURES[2:] and self.hidden_dim % 4:
            raise ValueError("hidden_dim must be divisible by the 4 attention heads")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
