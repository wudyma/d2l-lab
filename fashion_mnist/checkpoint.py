"""Atomic persistence and weights_only-compatible random states."""

import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


def atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save_checkpoint(payload: dict, path: Path) -> None:
    atomic_write(path, lambda stream: torch.save(payload, stream))


def load_checkpoint(path: str | Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format")
    # Earlier CNN runs stored the first convolution's width only in its weights.
    for payload in (checkpoint, checkpoint.get("best")):
        if payload is None:
            continue
        config = payload["config"]
        if config.get("architecture") == "cnn" and "cnn_channels" not in config:
            config["cnn_channels"] = payload["model_state"]["0.weight"].shape[0]
    return checkpoint


def write_json(payload, path: Path) -> None:
    content = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write(path, lambda stream: stream.write(content.encode("utf-8")))


def capture_rng(device: torch.device, generators: dict) -> dict:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "mps": torch.mps.get_rng_state() if device.type == "mps" else None,
        "loaders": {name: rng.get_state() for name, rng in generators.items()},
    }


def restore_rng(state: dict, device: torch.device, generators: dict) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
    )
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])
    if device.type == "mps":
        torch.mps.set_rng_state(state["mps"])
    for name, rng in generators.items():
        rng.set_state(state["loaders"][name])
