from copy import deepcopy
from pathlib import Path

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

LABELS = (
    "T-shirt",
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
PIXELS = 4


def read_partition(data, split):
    images = torch.from_numpy(data[f"{split}_images"]).float().unsqueeze(1) / 255
    labels = torch.from_numpy(data[f"{split}_labels"]).long()
    return images, labels


with np.load(data_file, allow_pickle=False) as data:
    train_data, val_data, test_data = [
        read_partition(data, split) for split in ("train", "val", "test")
    ]
    test_rows = data["test_rows"]
    assert not np.intersect1d(data["train_rows"], data["val_rows"]).size


# region shift
def translate(images, direction, pixels=PIXELS):
    padded = F.pad(images, (pixels, pixels, pixels, pixels))
    height, width = images.shape[-2:]
    shifted = images.clone()
    offsets = [(-pixels, 0), (pixels, 0), (0, -pixels), (0, pixels)]
    for index, (dy, dx) in enumerate(offsets, start=1):
        selected = direction == index
        top, left = pixels - dy, pixels - dx
        shifted[selected] = padded[selected, :, top : top + height, left : left + width]
    return shifted


# endregion shift


def network(convolution):
    if not convolution:
        return nn.Sequential(
            nn.Flatten(), nn.Linear(784, 10), nn.ReLU(), nn.Linear(10, 10)
        )
    return nn.Sequential(
        nn.Conv2d(1, 12, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(24 * 4 * 4, 10),
    )


@torch.inference_mode()
def logits_for(model, images):
    model.eval()
    return torch.cat([model(batch) for batch in images.split(128)])


def train(convolution, augment):
    torch.manual_seed(41)
    model = network(convolution)
    batches = DataLoader(
        TensorDataset(*train_data),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(35),
    )
    augmentation_rng = torch.Generator().manual_seed(36)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best_loss, best_weights, best_epoch = float("inf"), None, None
    for epoch in range(12):
        model.train()
        for images, labels in batches:
            # region train
            if augment:
                direction = torch.randint(
                    0, 8, (len(labels),), generator=augmentation_rng
                )
                images = translate(
                    images, direction
                )  # four codes leave the images unchanged
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            assert logits.shape == (len(labels), 10)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            # endregion train
        val_logits = logits_for(model, val_data[0])
        val_loss = F.cross_entropy(val_logits, val_data[1]).item()
        if val_loss < best_loss:
            best_loss, best_weights, best_epoch = (
                val_loss,
                deepcopy(model.state_dict()),
                epoch + 1,
            )
    model.load_state_dict(best_weights)
    return model, best_epoch


x_test, y_test = test_data
test_rng = torch.Generator().manual_seed(53)
directions = torch.randint(1, 5, (len(y_test),), generator=test_rng)
shifted_test = translate(x_test, directions)


def confusion(truth, predicted):
    return torch.bincount(10 * truth + predicted, minlength=100).reshape(10, 10)


results = {}
for name, convolution, augment in [
    ("MLP", False, False),
    ("CNN", True, False),
    ("CNN + shift", True, True),
]:
    model, epoch = train(convolution, augment)
    clean = logits_for(model, x_test).argmax(dim=1)
    shifted = logits_for(model, shifted_test).argmax(dim=1)
    matrix = confusion(y_test, shifted)
    counts = matrix - matrix.diag().diag()
    true_id, predicted_id = divmod(int(counts.argmax()), 10)
    count = sum(weight.numel() for weight in model.parameters())
    results[name] = clean, shifted
    print(
        f"{name}: params={count} checkpoint={epoch:2d} "
        f"clean={(clean == y_test).float().mean():.1%} shifted={(shifted == y_test).float().mean():.1%} "
        f"changed={(clean != shifted).float().mean():.1%} "
        f"shifted Shirt recall={matrix[6, 6] / matrix[6].sum():.1%}"
    )
    print(
        f"  top shifted confusion: {LABELS[true_id]} → {LABELS[predicted_id]} ({counts[true_id, predicted_id]})"
    )

# Inspect specific source rows instead of relying only on mean accuracy.
_, cnn_shifted = results["CNN"]
_, augmented_shifted = results["CNN + shift"]
recovered = torch.nonzero(
    (cnn_shifted != y_test) & (augmented_shifted == y_test)
).flatten()
print("示例：增强后修正的官方测试行:", test_rows[recovered[:6].tolist()].tolist())

# Compare both models on the same shifted examples whose true label is Shirt.
shirt = LABELS.index("Shirt")
for name in ("CNN", "CNN + shift"):
    row = confusion(y_test, results[name][1])[shirt]
    print(name, "实际为衬衫的预测计数:", dict(zip(LABELS, row.tolist(), strict=True)))

regressed = (y_test == shirt) & (cnn_shifted == shirt) & (augmented_shifted != shirt)
if regressed.any():
    shirt_example = int(torch.where(regressed)[0][0])
    print(
        "新增衬衫误分的官方测试行:",
        test_rows[shirt_example],
        "预测:",
        LABELS[cnn_shifted[shirt_example]],
        "→",
        LABELS[augmented_shifted[shirt_example]],
    )
