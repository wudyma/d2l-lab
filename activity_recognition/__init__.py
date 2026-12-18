"""Subject-independent smartphone activity recognition."""

from .config import Config
from .data import CLASS_NAMES, prepare_data
from .inference import Predictor, evaluate_checkpoint
from .model import build_model
from .training import train

__all__ = [
    "CLASS_NAMES",
    "Config",
    "Predictor",
    "build_model",
    "evaluate_checkpoint",
    "prepare_data",
    "train",
]
