from copy import deepcopy
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
DATASET = "fashion-mnist-course.npz"
course_data = (
    Path(__file__).resolve().parents[1] / "datasets"
    if "__file__" in globals()
    else Path("datasets")
)
data_file = Path(DATASET) if Path(DATASET).is_file() else course_data / DATASET
if not data_file.is_file():
    raise FileNotFoundError(f"Place {DATASET} next to the Notebook or in {course_data}")


def load(data, name):
    x = torch.from_numpy(data[f"{name}_images"]).float().unsqueeze(1) / 255
    y = torch.from_numpy(data[f"{name}_labels"]).long()
    return x, y


with np.load(data_file, allow_pickle=False) as data:
    (train_x, train_y), validation, test = [
        load(data, name) for name in ("train", "val", "test")
    ]

rng = torch.Generator().manual_seed(73)
selected = []
for label in range(10):
    rows = torch.where(train_y == label)[0]
    selected.append(rows[torch.randperm(len(rows), generator=rng)[:240]])
train_ids = torch.cat(selected)
train_data = TensorDataset(train_x[train_ids], train_y[train_ids])
BATCH_SIZE, EPOCHS = 64, 6
SEEDS = (13, 29)
RATES = {"Momentum SGD": (0.04, 0.80), "Adam": (0.003, 0.06)}


def network():
    return nn.Sequential(
        nn.Conv2d(1, 8, 5, padding=2),
        nn.ReLU(),
        nn.AvgPool2d(2),
        nn.Flatten(),
        nn.Linear(8 * 14 * 14, 10),
    )


@torch.inference_mode()
def evaluate(model, data):
    model.eval()
    images, truth = data
    logits = torch.cat([model(x) for x in images.split(128)])
    return F.cross_entropy(logits, truth).item(), (
        logits.argmax(1) == truth
    ).float().mean().item()


def train(initial_state, batch_seed, method, rate):
    model = network()
    model.load_state_dict(initial_state)
    batches = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(batch_seed),
    )
    if method == "Momentum SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    history = [(0, evaluate(model, validation)[0])]
    best = None
    steps = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, labels in batches:
            # region update
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            steps += 1
            # endregion update
        val_loss, _ = evaluate(model, validation)
        assert torch.isfinite(torch.tensor(val_loss)), (method, rate, epoch)
        history.append((steps, val_loss))
        if best is None or val_loss < best["loss"]:
            best = {
                "loss": val_loss,
                "step": steps,
                "weights": deepcopy(model.state_dict()),
            }
    return history, best


histories = {}
checkpoints = {}
for seed in SEEDS:
    torch.manual_seed(seed)
    initial = deepcopy(network().state_dict())
    for method, rates in RATES.items():
        for rate in rates:
            history, best = train(initial, seed + 100, method, rate)
            histories[method, rate, seed] = history
            checkpoints[method, rate, seed] = best
            print(
                f"{method} lr={rate:g} seed={seed}: val CE at steps "
                f"{[step for step, _ in history]} → {[round(loss, 3) for _, loss in history]}"
            )


# region select
def validation_score(method, rate):
    return mean(checkpoints[method, rate, seed]["loss"] for seed in SEEDS)


selected_rates = {
    method: min(rates, key=lambda rate: validation_score(method, rate))
    for method, rates in RATES.items()
}
# endregion select

test_results = {}
for method, rate in selected_rates.items():
    per_seed = []
    for seed in SEEDS:
        checkpoint = checkpoints[method, rate, seed]
        model = network()
        model.load_state_dict(checkpoint["weights"])
        _, accuracy = evaluate(model, test)
        per_seed.append((checkpoint["step"], accuracy))
    test_results[method] = per_seed
    print(
        f"{method} selected lr={rate:g} | best validation CE={validation_score(method, rate):.3f} "
        f"| checkpoint steps {[step for step, _ in per_seed]} "
        f"| test accuracy {[round(accuracy * 100, 1) for _, accuracy in per_seed]}"
    )
