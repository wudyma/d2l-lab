import csv
from copy import deepcopy
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)
DATASET = "wine-quality.zip"
course_data = (
    Path(__file__).resolve().parents[1] / "datasets"
    if "__file__" in globals()
    else Path("datasets")
)
data_file = Path(DATASET) if Path(DATASET).is_file() else course_data / DATASET
if not data_file.is_file():
    raise FileNotFoundError(f"Place {DATASET} next to the Notebook or in {course_data}")


def read_variant(archive, variant):
    with archive.open(f"winequality-{variant}.csv") as raw:
        reader = csv.DictReader(TextIOWrapper(raw, encoding="utf-8"), delimiter=";")
        columns = [key for key in reader.fieldnames if key != "quality"]
        rows = list(reader)
    x = torch.tensor([[float(row[key]) for key in columns] for row in rows])
    y = torch.tensor([int(row["quality"]) >= 7 for row in rows], dtype=torch.float32)
    return x, y, columns


with ZipFile(data_file) as archive:
    white_x, white_y, columns = read_variant(archive, "white")
    red_x, red_y, red_columns = read_variant(archive, "red")
assert columns == red_columns and len(columns) == 11


# region group_split
_, group_id = torch.unique(white_x, dim=0, return_inverse=True)
n_groups = int(group_id.max()) + 1
rng = torch.Generator().manual_seed(17)
groups = torch.randperm(n_groups, generator=rng)
train_size, val_size = int(0.60 * n_groups), int(0.20 * n_groups)
train_groups, val_groups, test_groups = groups.split(
    [train_size, val_size, n_groups - train_size - val_size]
)
train_ids, val_ids, test_ids = [
    torch.isin(group_id, part) for part in (train_groups, val_groups, test_groups)
]
# endregion group_split
assert (train_ids.int() + val_ids.int() + test_ids.int() == 1).all()
print(f"白葡萄酒记录 {len(white_y)}，唯一特征组 {n_groups}")
print(
    "白葡萄酒 train/val/test 样本数:",
    [int(ids.sum()) for ids in (train_ids, val_ids, test_ids)],
)

center = white_x[train_ids].mean(dim=0)
scale = white_x[train_ids].std(dim=0, correction=0).clamp_min(1e-6)
train_x, val_x, test_x = [
    (white_x[ids] - center) / scale for ids in (train_ids, val_ids, test_ids)
]
train_y, val_y, test_y = [white_y[ids] for ids in (train_ids, val_ids, test_ids)]
red_scaled = (red_x - center) / scale
loss_fn = nn.BCEWithLogitsLoss()


def train(kind):
    torch.manual_seed(21)
    if kind == "linear":
        model = nn.Sequential(nn.Linear(11, 1), nn.Flatten(0, 1))
    else:
        model = nn.Sequential(
            nn.Linear(11, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Flatten(0, 1),
        )
    batches = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(23),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    best_loss, best_state = float("inf"), None
    for _epoch in range(30):
        model.train()
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(x), y).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = loss_fn(model(val_x), val_y).item()
        if val_loss < best_loss:
            best_loss, best_state = val_loss, deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model


def classification(scores, tags, cut):
    selected = scores >= cut
    positives = tags.bool()
    tp = int((selected & positives).sum())
    fp = int((selected & ~positives).sum())
    fn = int((~selected & positives).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall, tp + fp, fn


# region threshold
def choose_threshold(scores, labels, min_recall=0.80):
    candidates = []
    for cut in torch.linspace(0, 1, 101).tolist():
        precision, recall, _, _ = classification(scores, labels, cut)
        if recall >= min_recall:
            candidates.append((precision, cut))
    return max(candidates)[1]


# endregion threshold


def report(name, scores, labels, cut):
    precision, recall, reviewed, missed = classification(scores, labels, cut)
    print(
        f"  {name} n={len(labels)} positive={labels.mean():.1%}: "
        f"precision={precision:.1%} recall={recall:.1%} reviewed={reviewed} missed={missed}"
    )


fitted = [(kind, train(kind)) for kind in ("linear", "mlp")]
alcohol_col = columns.index("alcohol")
high_alcohol = (
    test_x[:, alcohol_col] >= 0
)  # cutoff is the training mean, in original units
test_scores = {}
with torch.inference_mode():
    for kind, model in fitted:
        cutoff = choose_threshold(model(val_x).sigmoid(), val_y)
        test_scores[kind] = model(test_x).sigmoid()
        print(f"{kind} | threshold={cutoff:.2f}")
        report("验证白", model(val_x).sigmoid(), val_y, cutoff)
        report("测试白", test_scores[kind], test_y, cutoff)
        report("测试红", model(red_scaled).sigmoid(), red_y, cutoff)
        if kind == "mlp":
            report(
                "白 / 低于训练平均酒精度",
                test_scores[kind][~high_alcohol],
                test_y[~high_alcohol],
                cutoff,
            )
            report(
                "白 / 不低于训练平均酒精度",
                test_scores[kind][high_alcohol],
                test_y[high_alcohol],
                cutoff,
            )
