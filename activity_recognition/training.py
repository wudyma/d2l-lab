"""CPU classroom experiment. Checkpoint the minibatch order at epoch boundaries."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from fashion_mnist.checkpoint import write_json

from .checkpoint import FORMAT, environment, load_checkpoint, save_progress
from .config import Config
from .data import CLASS_NAMES, prepare_data
from .model import build_model


def scores(labels, predictions):
    n = len(CLASS_NAMES)
    matrix = torch.bincount(n * labels + predictions, minlength=n * n).view(n, n)
    support = matrix.sum(dim=1)
    tp = matrix.diag()
    recall = tp / support.clamp_min(1)
    f1 = 2 * tp / (support + matrix.sum(dim=0)).clamp_min(1)
    return {
        "accuracy": (tp.sum() / matrix.sum()).item(),
        "macro_f1": f1.mean().item(),
        "recall": dict(zip(CLASS_NAMES, recall.tolist(), strict=True)),
        "confusion": matrix.tolist(),
    }


@torch.inference_mode()
def evaluate(model, windows, labels):
    model.eval()
    logits = torch.cat([model(batch) for batch in windows.split(64)])
    return {
        "loss": F.cross_entropy(logits, labels).item(),
        **scores(labels, logits.argmax(1)),
    }


def train_one_epoch(model, loader, optimizer):
    model.train()
    total = 0.0
    for x, y in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


def train(
    run_dir, cfg: Config | None = None, *, resume=False, stop_after=None, verbose=True
):
    folder = Path(run_dir)
    torch.set_num_threads(1)
    data = prepare_data()
    metadata = data.metadata()
    if resume:
        state = load_checkpoint(folder / "last.pt")
        if "history" not in state or state["data"] != metadata:
            raise ValueError("checkpoint or dataset mismatch")
        saved = Config(**state["config"])
        if cfg is not None and cfg != saved:
            raise ValueError("resume requires the original config")
        cfg = saved
    else:
        cfg = cfg or Config()
        state = {
            "format": FORMAT,
            "config": asdict(cfg),
            "data": metadata,
            "history": [],
            "best": None,
        }
    history = state["history"]
    end = cfg.epochs if stop_after is None else stop_after
    if not 1 <= end <= cfg.epochs or end < len(history):
        raise ValueError("stop_after must be an absolute epoch within the run")
    if not resume:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError(
                f"{folder} is not empty. Resume or choose a new run directory."
            )
        write_json(asdict(cfg), folder / "config.json")
        write_json(environment(), folder / "environment.json")
        write_json(metadata, folder / "split.json")
    torch.manual_seed(cfg.seed)
    model = build_model(cfg)
    rng = torch.Generator().manual_seed(cfg.seed + 1)
    loader = DataLoader(
        TensorDataset(data.normalize(data.train.windows), data.train.labels),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=rng,
    )
    val = data.normalize(data.val.windows)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    if resume:
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["shuffle_rng"])
        torch.set_rng_state(state["torch_rng"])
        save_progress(folder, state)
    for epoch in range(len(history) + 1, end + 1):
        loss = train_one_epoch(model, loader, optimizer)
        val_result = evaluate(model, val, data.val.labels)
        score = val_result["macro_f1"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss,
                "val_loss": val_result["loss"],
                "val_macro_f1": score,
                "val_accuracy": val_result["accuracy"],
            }
        )
        improved = state["best"] is None or score > state["best"]["val_macro_f1"]
        if improved:
            state["best"] = {
                "format": FORMAT,
                "config": asdict(cfg),
                "data": metadata,
                "epoch": epoch,
                "val_macro_f1": score,
                "model_state": deepcopy(model.state_dict()),
            }
        state.update(
            epoch=epoch,
            model_state=model.state_dict(),
            optimizer=optimizer.state_dict(),
            shuffle_rng=rng.get_state(),
            torch_rng=torch.get_rng_state(),
        )
        save_progress(folder, state)
        message = (
            f"{cfg.architecture:12} {epoch:2}/{cfg.epochs}  loss {loss:.4f}  val F1 {score:.4f}"
            + (" *" if improved else "")
        )
        with (folder / "train.log").open("a", encoding="utf8") as log:
            print(message, file=log)
        if verbose:
            print(message, flush=True)
    return history
