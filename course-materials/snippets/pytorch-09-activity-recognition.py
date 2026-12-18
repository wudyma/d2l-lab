from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
DATASET = "uci-har-course.npz"
course_data = (
    Path(__file__).resolve().parents[1] / "datasets"
    if "__file__" in globals()
    else Path("datasets")
)
data_file = Path(DATASET) if Path(DATASET).is_file() else course_data / DATASET
if not data_file.is_file():
    raise FileNotFoundError(f"Place {DATASET} next to the Notebook or in {course_data}")

CLASSES = ("walk", "upstairs", "downstairs", "sit", "stand", "lie")


def read_partition(data, split):
    return (
        torch.from_numpy(data[f"{split}_windows"]).float(),
        torch.from_numpy(data[f"{split}_labels"]).long(),
        torch.from_numpy(data[f"{split}_subjects"]).long(),
    )


with np.load(data_file, allow_pickle=False) as data:
    train_windows, train_labels, train_subjects = read_partition(data, "train")
    test_windows, test_labels, test_subjects = read_partition(data, "test")


# region subjects
subjects = train_subjects.unique()
split_rng = torch.Generator().manual_seed(41)
validation_subjects = subjects[torch.randperm(len(subjects), generator=split_rng)[:4]]
validation_mask = torch.isin(train_subjects, validation_subjects)
assert not torch.isin(test_subjects, train_subjects).any()

mean = train_windows[~validation_mask].mean(dim=(0, 1))
scale = train_windows[~validation_mask].std(dim=(0, 1), correction=0).clamp_min(1e-5)
train_windows = (train_windows - mean) / scale
test_windows = (test_windows - mean) / scale
# endregion subjects
train_data = train_windows[~validation_mask], train_labels[~validation_mask]
validation_data = train_windows[validation_mask], train_labels[validation_mask]
print(
    "train/val/test windows:",
    len(train_data[1]),
    len(validation_data[1]),
    len(test_labels),
)
print("val subject IDs:", validation_subjects.sort().values.tolist())


class WindowStatistics(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 6))

    def forward(self, x):
        summary = torch.cat([x.mean(dim=1), x.std(dim=1, correction=0)], dim=1)
        return self.classifier(summary)


class ActivityGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=6, hidden_size=24, batch_first=True)
        self.classifier = nn.Linear(24, 6)

    def forward(self, x):
        states, _ = self.gru(x)
        return self.classifier(states[:, -1, :])


class ActivityAttention(nn.Module):
    def __init__(self, use_positions=True):
        super().__init__()
        self.project = nn.Linear(6, 24)
        position = 0.02 * torch.randn(64, 24)
        self.position = nn.Parameter(position) if use_positions else None
        self.attention = nn.MultiheadAttention(24, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(24)
        self.feedforward = nn.Sequential(
            nn.Linear(24, 48), nn.GELU(), nn.Linear(48, 24)
        )
        self.norm2 = nn.LayerNorm(24)
        self.classifier = nn.Linear(24, 6)

    # region encoder
    def forward(self, x):
        hidden = self.project(x)  # (B, 64, 24)
        if self.position is not None:
            hidden = hidden + self.position[: x.size(1)]
        attended, _ = self.attention(hidden, hidden, hidden, need_weights=False)
        hidden = self.norm1(hidden + attended)
        hidden = self.norm2(hidden + self.feedforward(hidden))
        return self.classifier(hidden.mean(dim=1))  # (B, 6)

    # endregion encoder


def scores(y, pred):
    matrix = torch.bincount(6 * y + pred, minlength=36).reshape(6, 6).float()
    tp = matrix.diag()
    recall = tp / matrix.sum(dim=1).clamp_min(1)
    macro_f1 = (2 * tp / (matrix.sum(dim=0) + matrix.sum(dim=1)).clamp_min(1)).mean()
    return macro_f1.item(), recall


@torch.inference_mode()
def predict(model, windows):
    model.eval()
    return torch.cat([model(batch).argmax(dim=1) for batch in windows.split(64)])


def train(model_type):
    torch.manual_seed(32)
    model = model_type()
    batches = DataLoader(
        TensorDataset(*train_data),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(33),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    peak, weights = -1.0, None
    for _epoch in range(24):
        model.train()
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        metric, _ = scores(validation_data[1], predict(model, validation_data[0]))
        if metric > peak:
            peak, weights = metric, deepcopy(model.state_dict())
    model.load_state_dict(weights)
    return model


# Each row gets its own permutation, shared across its six sensor channels.
perm_rng = torch.Generator().manual_seed(34)
time_order = torch.rand(test_windows.shape[:2], generator=perm_rng).argsort(dim=1)
permuted = test_windows.gather(1, time_order.unsqueeze(-1).expand_as(test_windows))
torch.testing.assert_close(
    test_windows.mean(dim=1), permuted.mean(dim=1), atol=1e-6, rtol=1e-5
)

result = {}
for name, model_type in [
    ("WindowStatistics", WindowStatistics),
    ("ActivityGRU", ActivityGRU),
    ("ActivityAttention", ActivityAttention),
    ("Attention without positions", lambda: ActivityAttention(use_positions=False)),
]:
    model = train(model_type)
    pred = predict(model, test_windows)
    shuffled = predict(model, permuted)
    f1, recall = scores(test_labels, pred)
    shuffled_f1, _ = scores(test_labels, shuffled)
    result[name] = (f1, shuffled_f1)
    counts = sum(p.numel() for p in model.parameters())
    print(f"{name} | params={counts} | macro F1={f1:.3f} | shuffled={shuffled_f1:.3f}")
    by_subject = [
        (
            int(s),
            (pred[test_subjects == s] == test_labels[test_subjects == s])
            .float()
            .mean()
            .item(),
        )
        for s in test_subjects.unique()
    ]
    print("  worst subject (ID, accuracy):", min(by_subject, key=lambda row: row[1]))
    print(
        "  recall:",
        dict(zip(CLASSES, [round(x, 3) for x in recall.tolist()], strict=True)),
    )
    if model_type is WindowStatistics:
        assert torch.equal(pred, shuffled)
    if isinstance(model, ActivityAttention) and model.position is None:
        # Self-attention is permutation equivariant here, and mean pooling is invariant.
        with torch.inference_mode():
            torch.testing.assert_close(model(test_windows[:8]), model(permuted[:8]))
print("无位置向量的注意力与均值池化通过时间排列不变性检查。")
