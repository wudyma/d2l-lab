"""Restore a portable classifier and measure temporal sensitivity."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoint import load_checkpoint
from .config import Config
from .data import CHANNELS, CLASS_NAMES, STEPS, prepare_data, time_shuffle
from .model import build_model
from .training import scores


def read_window(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    return np.loadtxt(path, delimiter=",", dtype=np.float32)


class Predictor:
    def __init__(self, checkpoint):
        self.state = load_checkpoint(checkpoint)
        self.cfg = Config(**self.state["config"])
        self.model = build_model(self.cfg)
        self.model.load_state_dict(self.state["model_state"])
        self.model.eval()
        self.mean = torch.tensor(self.state["data"]["mean"])
        self.scale = torch.tensor(self.state["data"]["scale"])

    @torch.inference_mode()
    def logits(self, windows):
        raw = torch.as_tensor(windows, dtype=torch.float32)
        if (
            raw.ndim != 3
            or raw.shape[1:] != (STEPS, len(CHANNELS))
            or not len(raw)
            or not torch.isfinite(raw).all()
        ):
            raise ValueError("expected finite windows shaped (batch, 64, 6)")
        return torch.cat(
            [self.model((x - self.mean) / self.scale) for x in raw.split(64)]
        )

    def predict(self, window, top_k=3):
        if not 1 <= top_k <= len(CLASS_NAMES):
            raise ValueError("top_k must be 1..6")
        logits = self.logits(torch.as_tensor(window).unsqueeze(0))
        values, indices = logits[0].softmax(0).topk(top_k)
        return [
            (CLASS_NAMES[i], float(v)) for i, v in zip(indices, values, strict=True)
        ]


def evaluate_checkpoint(checkpoint, data=None):
    data = data or prepare_data()
    predictor = Predictor(checkpoint)
    if predictor.state["data"] != data.metadata():
        raise ValueError("test dataset or preprocessing mismatch")
    test = data.test
    logits = predictor.logits(test.windows)
    pred = logits.argmax(1)
    shuffled = predictor.logits(time_shuffle(test.windows))
    by_person = {
        int(s): float(
            (pred[test.subjects == s] == test.labels[test.subjects == s]).float().mean()
        )
        for s in test.subjects.unique()
    }
    return {
        "architecture": predictor.cfg.architecture,
        "epoch": predictor.state["epoch"],
        "parameters": sum(p.numel() for p in predictor.model.parameters()),
        "loss": F.cross_entropy(logits, test.labels).item(),
        **scores(test.labels, pred),
        "subject_accuracy": by_person,
        "shuffled_macro_f1": scores(test.labels, shuffled.argmax(1))["macro_f1"],
        "changed_predictions": int((pred != shuffled.argmax(1)).sum()),
    }
