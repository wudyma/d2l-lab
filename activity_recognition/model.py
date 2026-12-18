"""All classifiers map a batch of (64, 6) windows to six raw logits."""

import torch
from torch import nn

from .config import Config
from .data import CHANNELS, CLASS_NAMES, STEPS


class RecurrentClassifier(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        cell = nn.RNN if cfg.architecture == "rnn" else nn.GRU
        self.encoder = cell(len(CHANNELS), cfg.hidden_dim, batch_first=True)
        self.classifier = nn.Linear(cfg.hidden_dim, len(CLASS_NAMES))

    def forward(self, x, *, inspect=False):
        states, _ = self.encoder(x)
        logits = self.classifier(states[:, -1])
        return (logits, states) if inspect else logits


class TransformerClassifier(nn.Module):
    """One post-LN encoder block. The entire observation is already available."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_dim
        self.project = nn.Linear(len(CHANNELS), d)
        # Draw in both runs so the ablation starts from identical shared weights.
        positions = torch.randn(STEPS, d) * 0.02
        self.position = (
            nn.Parameter(positions) if cfg.architecture == "transformer" else None
        )
        self.attention = nn.MultiheadAttention(d, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.norm2 = nn.LayerNorm(d)
        self.classifier = nn.Linear(d, len(CLASS_NAMES))

    def forward(self, x, *, inspect=False):
        h = self.project(x)
        if self.position is not None:
            h = h + self.position[: x.size(1)]
        attended, weights = self.attention(
            h, h, h, need_weights=inspect, average_attn_weights=False
        )
        h = self.norm1(h + attended)
        h = self.norm2(h + self.ffn(h))
        logits = self.classifier(h.mean(dim=1))
        return (logits, weights) if inspect else logits


def build_model(cfg: Config):
    if cfg.architecture in ("rnn", "gru"):
        return RecurrentClassifier(cfg)
    return TransformerClassifier(cfg)
