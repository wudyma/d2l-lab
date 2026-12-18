"""UCI HAR course subset, with one subject split shared across architectures."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DATA_FILE = (
    Path(__file__).resolve().parents[1] / "course-materials/datasets/uci-har-course.npz"
)
CLASS_NAMES = ("walk", "upstairs", "downstairs", "sit", "stand", "lie")
CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
STEPS = 64


@dataclass
class Partition:
    windows: torch.Tensor  # Original sensor units
    labels: torch.Tensor
    subjects: torch.Tensor

    def select(self, mask):
        return Partition(self.windows[mask], self.labels[mask], self.subjects[mask])


@dataclass
class DataBundle:
    train: Partition
    val: Partition
    test: Partition
    mean: torch.Tensor
    scale: torch.Tensor
    sha256: str

    def normalize(self, windows):
        return (windows - self.mean) / self.scale

    def metadata(self):
        return {
            "sha256": self.sha256,
            "subjects": {
                s: getattr(self, s).subjects.unique().tolist()
                for s in ("train", "val", "test")
            },
            "channels": CHANNELS,
            "classes": CLASS_NAMES,
            "steps": STEPS,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
        }


def prepare_data(path=DATA_FILE) -> DataBundle:
    with np.load(path, allow_pickle=False) as archive:

        def read(split):
            return Partition(
                *(
                    torch.from_numpy(archive[f"{split}_{key}"]).to(dtype)
                    for key, dtype in (
                        ("windows", torch.float32),
                        ("labels", torch.long),
                        ("subjects", torch.long),
                    )
                )
            )

        pool, test = read("train"), read("test")
    if torch.isin(test.subjects, pool.subjects).any():
        raise ValueError("test subjects overlap training pool")
    people = pool.subjects.unique()
    rng = torch.Generator().manual_seed(41)
    held_out = people[torch.randperm(len(people), generator=rng)[:4]]
    mask = torch.isin(pool.subjects, held_out)
    train, val = pool.select(~mask), pool.select(mask)
    return DataBundle(
        train,
        val,
        test,
        train.windows.mean((0, 1)),
        train.windows.std((0, 1), correction=0).clamp_min(1e-5),
        hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    )


def time_shuffle(windows):
    """One permutation per window, always moving all sensor axes together."""
    rng = torch.Generator().manual_seed(34)
    indices = torch.rand(windows.shape[:2], generator=rng).argsort(dim=1)
    return windows.gather(1, indices.unsqueeze(-1).expand_as(windows))
