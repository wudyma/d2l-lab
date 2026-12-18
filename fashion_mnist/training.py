"""Training, validation, durable logs, and epoch-boundary resume."""

import hashlib
import json
import logging
import math
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.nn import functional as F

from .checkpoint import (
    atomic_write,
    capture_rng,
    load_checkpoint,
    restore_rng,
    save_checkpoint,
    write_json,
)
from .config import DEFAULT_CNN_CHANNELS, Config
from .data import CLASS_NAMES, DataBundle, prepare_data, shift_images
from .model import build_model


def get_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(cfg: Config) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(cfg.deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = cfg.deterministic


def environment(device: torch.device) -> dict:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout
        )
    except (OSError, subprocess.SubprocessError):
        revision, dirty = None, None
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source.update(path.name.encode())
        source.update(path.read_bytes())
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor(),
        "torch_threads": torch.get_num_threads(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "git_revision": revision,
        "git_dirty": dirty,
        "source_sha256": source.hexdigest(),
    }


@contextmanager
def run_logger(path: Path, resume: bool):
    logger = logging.Logger(f"fashion_mnist.{path.resolve()}")
    formatter = logging.Formatter("%(asctime)s | %(message)s")
    handlers = [
        logging.StreamHandler(),
        logging.FileHandler(path, mode="a" if resume else "w", encoding="utf-8"),
    ]
    for handler in handlers:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    try:
        yield logger
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


def train_one_epoch(model, loader, optimizer, device) -> dict:
    model.train()
    loss_sum, correct, seen = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, targets)
        batch_loss = loss.item()
        if not math.isfinite(batch_loss):
            raise FloatingPointError(
                "non-finite training loss; checkpoint not advanced"
            )
        loss.backward()
        optimizer.step()
        count = targets.numel()
        loss_sum += batch_loss * count
        correct += (logits.detach().argmax(1) == targets).sum().item()
        seen += count
    if seen == 0:
        raise ValueError("empty training loader")
    return {"loss": loss_sum / seen, "accuracy": correct / seen, "samples": seen}


class _EvaluationTotals:
    def __init__(self, with_confusion: bool):
        self.loss_sum = 0.0
        self.correct = 0
        self.seen = 0
        classes = len(CLASS_NAMES)
        self.confusion = (
            torch.zeros(classes, classes, dtype=torch.int64) if with_confusion else None
        )

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        self.loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
        predictions = logits.argmax(1)
        self.correct += (predictions == targets).sum().item()
        self.seen += targets.numel()
        if self.confusion is not None:
            classes = self.confusion.size(0)
            pairs = targets.cpu() * classes + predictions.cpu()
            self.confusion += torch.bincount(pairs, minlength=classes**2).view_as(
                self.confusion
            )
        return predictions

    def metrics(self) -> dict:
        if self.seen == 0:
            raise ValueError("empty evaluation loader")
        if not math.isfinite(self.loss_sum):
            raise FloatingPointError("non-finite evaluation loss")
        result = {
            "loss": self.loss_sum / self.seen,
            "accuracy": self.correct / self.seen,
            "samples": self.seen,
        }
        if self.confusion is not None:
            result["confusion_matrix"] = self.confusion.tolist()
            result["class_recall"] = {
                name: correct / total if total else None
                for name, correct, total in zip(
                    CLASS_NAMES,
                    self.confusion.diag().tolist(),
                    self.confusion.sum(1).tolist(),
                    strict=True,
                )
            }
        return result


@torch.inference_mode()
def evaluate(
    model,
    loader,
    device,
    *,
    with_confusion: bool = False,
    shift_pixels: int = 0,
    shift_seed: int = 0,
    preprocessing: dict | None = None,
) -> dict:
    """Optionally evaluate paired translations on normalized Fashion-MNIST images."""
    if not 0 <= shift_pixels < 28:
        raise ValueError("shift_pixels must be in [0, 28)")
    clean = _EvaluationTotals(with_confusion)
    shifted = None
    if shift_pixels:
        if preprocessing is None:
            raise ValueError("shifted evaluation requires preprocessing statistics")
        fill = (
            torch.zeros((), dtype=torch.float32)
            .sub(preprocessing["mean"])
            .div(preprocessing["std"])
            .item()
        )
        rng = torch.Generator().manual_seed(shift_seed)
        shifted = _EvaluationTotals(with_confusion)
    changed = 0
    model.eval()
    for images, targets in loader:
        targets = targets.to(device, non_blocking=True)
        logits = model(images.to(device, non_blocking=True))
        predictions = clean.update(logits, targets)
        if shifted is not None:
            directions = torch.randint(4, (len(images),), generator=rng).to(
                images.device
            )
            translated = shift_images(images, directions, shift_pixels, fill)
            logits = model(translated.to(device, non_blocking=True))
            shifted_predictions = shifted.update(logits, targets)
            changed += (predictions != shifted_predictions).sum().item()

    result = clean.metrics()
    if shifted is not None:
        shifted_result = shifted.metrics()
        result["shifted"] = {
            "pixels": shift_pixels,
            "seed": shift_seed,
            **shifted_result,
            "accuracy_delta": shifted_result["accuracy"] - result["accuracy"],
            "prediction_change_rate": changed / clean.seen,
        }
    return result


def write_metrics(history: list[dict], path: Path) -> None:
    # Checkpoint history is authoritative: rewriting also removes stale rows left
    # by a crash and makes resume idempotent (one row per completed epoch).
    content = "".join(json.dumps(row, allow_nan=False) + "\n" for row in history)
    atomic_write(path, lambda stream: stream.write(content.encode()))


@dataclass
class TrainingResult:
    model: torch.nn.Module  # Last epoch; use best.pt for final evaluation.
    history: list[dict]
    data: DataBundle
    device: torch.device


def train(
    cfg: Config,
    *,
    device: str = "auto",
    resume: bool = False,
    stop_after: int | None = None,
    download: bool = True,
) -> TrainingResult:
    """Train to cfg.epochs; stop_after simulates an epoch-boundary interruption.

    Resume uses the original schedule horizon. Changing epochs is a new
    experiment, not an equivalent continuation of a cosine schedule.
    """
    if stop_after is not None and not 1 <= stop_after <= cfg.epochs:
        raise ValueError("stop_after must be between 1 and cfg.epochs")
    output = cfg.output
    checkpoint = load_checkpoint(output / "last.pt") if resume else None
    if cfg.architecture == "cnn" and cfg.cnn_channels is None:
        saved_config = checkpoint["config"] if checkpoint else {}
        cfg = replace(
            cfg, cnn_channels=saved_config.get("cnn_channels") or DEFAULT_CNN_CHANNELS
        )
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"run directory is not empty: {output}; resume or rename it"
        )
    if checkpoint:
        ignored = {"data_dir", "run_dir"}
        saved_config = asdict(Config(**checkpoint["config"]))
        changes = [
            key
            for key, value in asdict(cfg).items()
            if key not in ignored and saved_config[key] != value
        ]
        if changes:
            raise ValueError(f"resume configuration changed: {', '.join(changes)}")
    target = get_device(device)
    if checkpoint and checkpoint["environment"]["device"] != str(target):
        raise ValueError(
            "resume requires the original device; inference can use any device"
        )
    seed_everything(cfg)
    data = prepare_data(
        cfg,
        target,
        saved_state=checkpoint["data_state"] if checkpoint else None,
        download=download,
    )
    model = build_model(cfg).to(target)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    history, best, bad_epochs, start = [], None, 0, 0
    if checkpoint:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        history, best = checkpoint["history"], checkpoint["best"]
        bad_epochs, start = checkpoint["bad_epochs"], checkpoint["epoch"]
        # Restore last, after model initialization and data preparation consumed RNG.
        restore_rng(checkpoint["rng_state"], target, data.generators)
    output.mkdir(parents=True, exist_ok=True)
    current_environment = environment(target)
    with run_logger(output / "train.log", resume) as logger:
        if not resume:
            write_json(asdict(cfg), output / "config.json")
            write_json(current_environment, output / "environment.json")
        else:
            logger.info("resuming after epoch %d", start)
            if current_environment != checkpoint["environment"]:
                logger.warning(
                    "environment/source changed; exact replay is not guaranteed"
                )
            # last.pt embeds best to recover even if interruption occurred between
            # committing last.pt and updating best.pt / metrics.jsonl.
            save_checkpoint(best, output / "best.pt")
        write_metrics(history, output / "metrics.jsonl")
        logger.info(
            "device=%s train=%d val=%d test=%d",
            target,
            len(data.train.dataset),
            len(data.val.dataset),
            len(data.test.dataset),
        )
        end = min(cfg.epochs, stop_after or cfg.epochs)
        if bad_epochs >= cfg.patience:
            logger.info("early stopping already reached; keeping the saved state")
            end = start
        for epoch in range(start + 1, end + 1):
            started = time.perf_counter()
            lr_used = optimizer.param_groups[0]["lr"]
            training = train_one_epoch(model, data.train, optimizer, target)
            validation = evaluate(model, data.val, target)
            scheduler.step()
            improved = (
                best is None or validation["loss"] < best["val_loss"] - cfg.min_delta
            )
            bad_epochs = 0 if improved else bad_epochs + 1
            row = {
                "epoch": epoch,
                "train_loss": training["loss"],
                "train_accuracy": training["accuracy"],
                "val_loss": validation["loss"],
                "val_accuracy": validation["accuracy"],
                "lr": lr_used,
                "next_lr": optimizer.param_groups[0]["lr"],
                "seconds": time.perf_counter() - started,
                "improved": improved,
                "bad_epochs": bad_epochs,
            }
            history.append(row)
            if improved:
                best = {
                    "format_version": 1,
                    "epoch": epoch,
                    "val_loss": validation["loss"],
                    "config": asdict(cfg),
                    "class_names": list(CLASS_NAMES),
                    "preprocessing": data.state["preprocessing"],
                    "model_state": {
                        name: value.detach().cpu().clone()
                        for name, value in model.state_dict().items()
                    },
                }
            payload = {
                "format_version": 1,
                "epoch": epoch,
                "config": asdict(cfg),
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "bad_epochs": bad_epochs,
                "best": best,
                "history": history,
                "data_state": data.state,
                "rng_state": capture_rng(target, data.generators),
                "environment": current_environment,
            }
            save_checkpoint(payload, output / "last.pt")
            if improved:
                save_checkpoint(best, output / "best.pt")
            write_metrics(history, output / "metrics.jsonl")
            logger.info(
                "epoch %02d/%02d | train %.4f / %.2f%% | val %.4f / %.2f%% | "
                "lr %.2e | %.1fs%s",
                epoch,
                cfg.epochs,
                training["loss"],
                training["accuracy"] * 100,
                validation["loss"],
                validation["accuracy"] * 100,
                lr_used,
                row["seconds"],
                " | best" if improved else "",
            )
            if bad_epochs >= cfg.patience:
                logger.info(
                    "early stopping after %d epochs without improvement", bad_epochs
                )
                break
    return TrainingResult(model, history, data, target)
