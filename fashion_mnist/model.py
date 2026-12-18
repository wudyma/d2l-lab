"""MLP and convolutional classifiers returning unnormalized logits."""

from torch import nn

from .config import DEFAULT_CNN_CHANNELS, Config
from .data import CLASS_NAMES


def build_model(cfg: Config) -> nn.Module:
    if cfg.architecture == "cnn":
        channels = cfg.cnn_channels or DEFAULT_CNN_CHANNELS
        # Two local feature extractors reduce 28x28 to 14x14 and then 7x7.
        # Pool to a coarse spatial grid before the linear classifier.
        return nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(channels, 24, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False),
            nn.Flatten(),
            nn.Dropout(cfg.dropout),
            nn.Linear(24 * 4 * 4, len(CLASS_NAMES)),
        )
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, cfg.hidden_dim),
        nn.ReLU(),
        nn.Dropout(cfg.dropout),
        nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        nn.ReLU(),
        nn.Dropout(cfg.dropout),
        nn.Linear(cfg.hidden_dim, len(CLASS_NAMES)),
    )
