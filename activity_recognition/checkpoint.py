"""Activity-specific schema with the same atomic I/O as the image lab."""

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

from fashion_mnist.checkpoint import atomic_write, save_checkpoint

from .data import CHANNELS, CLASS_NAMES, STEPS

FORMAT = "uci-har-course-v1"


def environment():
    folder = Path(__file__).parent
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=folder,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=folder)
        )
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "git_revision": revision,
        "git_dirty": dirty,
        "source_sha256": hashlib.sha256(
            b"".join(p.read_bytes() for p in sorted(folder.glob("*.py")))
        ).hexdigest(),
    }


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT:
        raise ValueError("expected an activity recognition checkpoint")
    data = state["data"]
    if (data["channels"], data["steps"], data["classes"]) != (
        CHANNELS,
        STEPS,
        CLASS_NAMES,
    ):
        raise ValueError("incompatible input or labels")
    return state


def save_progress(folder, state):
    # last.pt includes its own copy of the best weights. The other files are rebuildable.
    save_checkpoint(state, folder / "last.pt")
    save_checkpoint(state["best"], folder / "best.pt")
    lines = "".join(json.dumps(row, allow_nan=False) + "\n" for row in state["history"])
    atomic_write(folder / "metrics.jsonl", lambda stream: stream.write(lines.encode()))
