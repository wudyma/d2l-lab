import math

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)


# region data
def make_rings(size, seed, flip_labels=0.0):
    rng = torch.Generator().manual_seed(seed)
    labels = torch.arange(size) % 2
    angle = 2 * math.pi * torch.rand(size, generator=rng)
    radius = 0.65 + 0.7 * labels + 0.16 * torch.randn(size, generator=rng)
    coordinates = radius[:, None] * torch.stack([angle.cos(), angle.sin()], dim=1)
    noise_features = torch.randn(size, 4, generator=rng)
    x = torch.cat([coordinates, noise_features], dim=1)
    flip = torch.rand(size, generator=rng) < flip_labels
    return x, labels ^ flip.long(), radius


# endregion data


x_train, y_train, _ = make_rings(1024, seed=10, flip_labels=0.12)
x_val, y_val, _ = make_rings(384, seed=20)
x_test, y_test, radius_test = make_rings(512, seed=30)
mean = x_train.mean(dim=0)
scale = x_train.std(dim=0).clamp_min(1e-6)
x_train, x_val, x_test = [(x - mean) / scale for x in (x_train, x_val, x_test)]
loss_fn = nn.CrossEntropyLoss()


@torch.inference_mode()
def evaluate(model, x, y):
    model.eval()
    logits = model(x)
    assert logits.shape == (len(y), 2)
    return loss_fn(logits, y).item(), logits.argmax(dim=1)


def train(activation):
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(6, 32), activation, nn.Linear(32, 2))
    batches = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(40),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    best_loss = float("inf")
    history = []

    for epoch in range(40):
        # region step
        model.train()
        train_total = 0.0
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)  # (batch, 2) 原始 logits
            loss = loss_fn(logits, y)  # y: (batch,) 整数类别
            loss.backward()
            optimizer.step()
            train_total += loss.item() * len(y)
        train_loss = train_total / len(batches.dataset)
        # endregion step

        # region select
        val_loss, _ = evaluate(model, x_val, y_val)
        history.append((train_loss, val_loss))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch + 1
            best_weights = {
                k: v.detach().clone() for k, v in model.state_dict().items()
            }
        # endregion select

    model.load_state_dict(best_weights)
    return model, best_epoch, history


# 先在验证集上分别选轮次，随后统一报告测试集。
runs = [
    (name, *train(activation))
    for name, activation in [
        ("无激活", nn.Identity()),
        ("ReLU", nn.ReLU()),
    ]
]
near_boundary = (radius_test - 1.0).abs() < 0.18
assert near_boundary.any() and (~near_boundary).any()
test_accuracy = {}
for name, model, epoch, history in runs:
    loss, pred = evaluate(model, x_test, y_test)
    correct = (pred == y_test).float()
    test_accuracy[name] = correct.mean().item()
    print(
        f"{name:4s} | 最佳轮次 {epoch:2d} | 测试 CE {loss:.3f} | 准确率 {correct.mean():.1%}"
    )
    print(
        f"  边界附近 {int(near_boundary.sum())} 条: {correct[near_boundary].mean():.1%}"
        f" | 远离边界 {int((~near_boundary).sum())} 条: {correct[~near_boundary].mean():.1%}"
    )
    print(f"  第 1 轮 / 入选轮 CE（训练,验证）: {history[0]} → {history[epoch - 1]}")
assert test_accuracy["ReLU"] > test_accuracy["无激活"] + 0.20
