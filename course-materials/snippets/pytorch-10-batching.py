import platform
from copy import deepcopy
from itertools import cycle, islice
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(47)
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

with np.load(data_file, allow_pickle=False) as data:
    train_data, val_data, test_data = [
        (
            torch.from_numpy(data[f"{split}_images"]).float().unsqueeze(1) / 255,
            torch.from_numpy(data[f"{split}_labels"]).long(),
        )
        for split in ("train", "val", "test")
    ]

model = nn.Sequential(
    nn.Conv2d(1, 8, 5, padding=2),
    nn.ReLU(),
    nn.AvgPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1),
    nn.ReLU(),
    nn.AvgPool2d(2),
    nn.Flatten(),
    nn.Linear(16 * 7 * 7, 10),
)
BATCH, MICRO = 70, 32


# region update
def accumulate_step(model, optimizer, images, labels, micro_size):
    optimizer.zero_grad(set_to_none=True)
    for x, y in zip(images.split(micro_size), labels.split(micro_size), strict=True):
        loss_sum = F.cross_entropy(model(x), y, reduction="sum")
        (loss_sum / len(labels)).backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()


# endregion update


def compare_one_step(model, images, labels):
    reference, correct, naive = (deepcopy(model).double() for _ in range(3))
    images = images.double()
    F.cross_entropy(reference(images), labels).backward()
    pieces = list(zip(images.split(MICRO), labels.split(MICRO), strict=True))
    for x, y in pieces:
        (F.cross_entropy(correct(x), y, reduction="sum") / len(labels)).backward()
        (F.cross_entropy(naive(x), y) / len(pieces)).backward()

    def gradient(net):
        return torch.cat([p.grad.flatten() for p in net.parameters()])

    g = gradient(reference)
    torch.testing.assert_close(gradient(correct), g, rtol=1e-8, atol=1e-10)
    relative = [
        ((gradient(net) - g).norm() / g.norm()).item() for net in (correct, naive)
    ]
    for net in (reference, correct, naive):
        nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        torch.optim.SGD(net.parameters(), lr=0.1).step()
    for a, b in zip(reference.parameters(), correct.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-10)
    print(
        f"同一批 {len(labels)} 图，微批尺寸 {[len(y) for _, y in pieces]}"
        f" | 正确 / 等权相对梯度误差 {relative[0]:.3g} / {relative[1]:.3g}"
    )
    return relative


audit_images, audit_labels = train_data[0][:BATCH], train_data[1][:BATCH]
relative_error = compare_one_step(model, audit_images, audit_labels)


@torch.inference_mode()
def evaluate(model, data):
    model.eval()
    x, y = data
    logits = torch.cat([model(batch) for batch in x.split(64)])
    return F.cross_entropy(logits, y).item(), (
        logits.argmax(1) == y
    ).float().mean().item()


batches = DataLoader(
    TensorDataset(*train_data),
    batch_size=BATCH,
    shuffle=True,
    generator=torch.Generator().manual_seed(53),
)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
best_loss, best_weights = float("inf"), None
for epoch in range(5):
    model.train()
    for images, labels in batches:
        accumulate_step(model, optimizer, images, labels, MICRO)
    val_loss, val_accuracy = evaluate(model, val_data)
    if val_loss < best_loss:
        best_loss, best_weights = val_loss, deepcopy(model.state_dict())
    print(f"第 {epoch + 1} 轮 | 验证 CE {val_loss:.3f} | 准确率 {val_accuracy:.1%}")
model.load_state_dict(best_weights)
_, test_accuracy = evaluate(model, test_data)
print(f"测试准确率 {test_accuracy:.1%}")


# region timing
@torch.inference_mode()
def benchmark(model, batches, repeats=3):
    for batch in islice(cycle(batches), 30):
        model(batch)  # CPU 预热
    durations = []
    for batch in batches * repeats:
        start = perf_counter_ns()
        model(batch)
        durations.append((perf_counter_ns() - start) / 1e6)
    p95 = sorted(durations)[ceil(0.95 * len(durations)) - 1]
    images_per_second = sum(map(len, batches)) * repeats / (sum(durations) / 1000)
    return median(durations), p95, images_per_second, len(durations)


# endregion timing


# Put equal numbers of test images inside the timed region for each batch size.
inputs = test_data[0][:960]
timings = {}
print(
    f"CPU {platform.machine()} | PyTorch {torch.__version__} | threads={torch.get_num_threads()}"
)
with torch.inference_mode():
    one_at_a_time = torch.cat([model(x) for x in inputs.split(1)])
    for batch_size in (1, 8, 32):
        chunks = list(inputs.split(batch_size))
        logits = torch.cat([model(x) for x in chunks])
        torch.testing.assert_close(logits, one_at_a_time, atol=1e-5, rtol=1e-5)
        timings[batch_size] = benchmark(model, chunks)
        p50, p95, throughput, calls = timings[batch_size]
        print(
            f"batch {batch_size:2d} | {calls:4d} calls | p50 {p50:.3f} ms "
            f"| p95 {p95:.3f} ms | {throughput:.0f} images/s"
        )
