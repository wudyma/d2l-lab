"""Stratified split, train-only statistics, and independently seeded loaders."""

import hashlib
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision.transforms import v2

from .config import Config

CLASS_NAMES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


def build_transform(preprocessing: dict) -> v2.Compose:
    return v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([preprocessing["mean"]], [preprocessing["std"]]),
        ]
    )


def shift_images(
    images: torch.Tensor, directions: torch.Tensor, pixels: int, fill: float
) -> torch.Tensor:
    """Translate NCHW images up, down, left, or right by their direction IDs."""
    height, width = images.shape[-2:]
    padded = F.pad(images, (pixels,) * 4, value=fill)
    shifted = torch.empty_like(images)
    for direction, (top, left) in enumerate(
        ((2 * pixels, pixels), (0, pixels), (pixels, 2 * pixels), (pixels, 0))
    ):
        selected = directions == direction
        shifted[selected] = padded[selected, :, top : top + height, left : left + width]
    return shifted


class TensorFashionMNIST(Dataset):
    def __init__(self, dataset, preprocessing: dict, *, augment: bool = False):
        self.data = dataset.data
        self.targets = dataset.targets
        self.transform = build_transform(preprocessing)
        self.crop = v2.RandomCrop(28, padding=2) if augment else None

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index):
        image = self.data[index].unsqueeze(0)
        if self.crop is not None:
            image = self.crop(image)
        return self.transform(image), int(self.targets[index])

    def __getitems__(self, indices):
        images = self.data[indices].unsqueeze(1)
        if self.crop is not None:
            # RandomCrop draws one offset per call, so apply it per image.
            images = torch.stack([self.crop(image) for image in images])
        return list(
            zip(self.transform(images), self.targets[indices].tolist(), strict=True)
        )


def stratified_split(targets, fraction: float, seed: int):
    generator = torch.Generator().manual_seed(seed)
    training, validation = [], []
    for label in range(len(CLASS_NAMES)):
        indices = torch.where(targets == label)[0]
        if len(indices) < 2:
            raise ValueError("each class needs at least two training samples")
        indices = indices[torch.randperm(len(indices), generator=generator)]
        count = max(1, min(len(indices) - 1, round(len(indices) * fraction)))
        validation.append(indices[:count])
        training.append(indices[count:])
    return torch.cat(training), torch.cat(validation)


def training_statistics(images, indices) -> dict:
    total = squared = 0.0
    count = 0
    for chunk in indices.split(1024):
        pixels = images[chunk].to(torch.float64) / 255
        total += pixels.sum().item()
        squared += pixels.square().sum().item()
        count += pixels.numel()
    mean = total / count
    std = max(0.0, squared / count - mean**2) ** 0.5
    if std == 0:
        raise ValueError("training images have zero variance")
    return {"mean": mean, "std": std, "image_size": [28, 28], "channels": 1}


def seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    state: dict
    generators: dict[str, torch.Generator]


def _make_loader(
    dataset: Dataset,
    cfg: Config,
    device: torch.device,
    generator: torch.Generator,
    *,
    training: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size if training else cfg.eval_batch_size,
        shuffle=training,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
        # Spawn avoids inheriting initialized accelerator/OpenMP state.
        multiprocessing_context="spawn" if cfg.num_workers else None,
        # Recreate workers so saved generator states also control worker RNG on resume.
        persistent_workers=False,
        drop_last=False,
    )


def prepare_test_loader(
    cfg: Config,
    preprocessing: dict,
    device: torch.device,
    *,
    download: bool = True,
    generator: torch.Generator | None = None,
) -> DataLoader:
    raw = datasets.FashionMNIST(cfg.data_dir, train=False, download=download)
    if generator is None:
        generator = torch.Generator().manual_seed(cfg.seed + 2)
    return _make_loader(TensorFashionMNIST(raw, preprocessing), cfg, device, generator)


def prepare_data(
    cfg: Config,
    device: torch.device | None = None,
    *,
    saved_state: dict | None = None,
    download: bool = True,
) -> DataBundle:
    device = device or torch.device("cpu")
    raw = datasets.FashionMNIST(cfg.data_dir, train=True, download=download)
    digest = hashlib.sha256()
    for tensor in (raw.data, raw.targets):
        digest.update(memoryview(tensor.numpy()))
    fingerprint = digest.hexdigest()

    if saved_state is None:
        train_indices, val_indices = stratified_split(
            raw.targets, cfg.val_fraction, cfg.seed
        )
        state = {
            "fingerprint": fingerprint,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "preprocessing": training_statistics(raw.data, train_indices),
        }
    else:
        if fingerprint != saved_state["fingerprint"]:
            raise ValueError("training data differ from checkpoint")
        state = saved_state

    preprocessing = state["preprocessing"]
    train_set = Subset(
        TensorFashionMNIST(raw, preprocessing, augment=cfg.augment),
        state["train_indices"].tolist(),
    )
    val_set = Subset(
        TensorFashionMNIST(raw, preprocessing), state["val_indices"].tolist()
    )
    generators = {
        name: torch.Generator().manual_seed(cfg.seed + offset)
        for offset, name in enumerate(("train", "val", "test"))
    }

    return DataBundle(
        _make_loader(train_set, cfg, device, generators["train"], training=True),
        _make_loader(val_set, cfg, device, generators["val"]),
        prepare_test_loader(
            cfg, preprocessing, device, download=download, generator=generators["test"]
        ),
        state,
        generators,
    )
