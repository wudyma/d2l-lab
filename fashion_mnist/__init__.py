"""Reusable Fashion-MNIST experiment documented in notebooks/fashion-mnist.ipynb."""

from .config import Config
from .data import CLASS_NAMES, prepare_data
from .inference import Predictor
from .training import evaluate, train

__all__ = ["CLASS_NAMES", "Config", "Predictor", "evaluate", "prepare_data", "train"]
