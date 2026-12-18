import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)


def make_images(size, seed, marker):
    """类别由中间的线段方向决定，左上角标记是伪相关。"""
    rng = torch.Generator().manual_seed(seed)
    labels = torch.arange(size) % 2
    images = 0.12 * torch.randn(size, 1, 16, 16, generator=rng)
    locations = torch.randint(5, 12, (size, 2), generator=rng)
    for image, label, (row, col) in zip(
        images, labels, locations.tolist(), strict=True
    ):
        if label == 0:
            image[0, row - 3 : row + 4, col] += 1
        else:
            image[0, row, col - 3 : col + 4] += 1

    if marker == "random":
        marker_labels = torch.randint(0, 2, (size,), generator=rng)
    else:
        marker_labels = labels if marker == "aligned" else 1 - labels
    images[:, 0, :2, :2] += (2 * marker_labels - 1)[:, None, None]
    return images, labels


# region model
def make_model():
    return nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),  # (B, 8, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),  # (B, 8, 8, 8)
        nn.Conv2d(8, 12, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Flatten(),  # (B, 12 * 8 * 8)
        nn.Linear(12 * 8 * 8, 2),  # (B, 2)
    )


# endregion model


def train(images, labels):
    torch.manual_seed(7)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    batches = DataLoader(
        TensorDataset(images, labels),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(4),
    )
    model.train()
    for _ in range(12):
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            assert logits.shape == (len(y), 2)
            loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
    return model.eval()


# region paired
x_train, y_train = make_images(512, seed=11, marker="aligned")
random_train, _ = make_images(512, seed=11, marker="random")
same_test, y_test = make_images(256, seed=21, marker="aligned")
flip_test, _ = make_images(256, seed=21, marker="reversed")
assert torch.equal(same_test[:, :, 2:, :], flip_test[:, :, 2:, :])
assert torch.equal(same_test[:, :, :2, 2:], flip_test[:, :, :2, 2:])
# endregion paired


@torch.inference_mode()
def evaluate(model):
    same = model(same_test).argmax(dim=1)
    flipped = model(flip_test).argmax(dim=1)
    return (
        (same == y_test).float().mean().item(),
        (flipped == y_test).float().mean().item(),
        (same != flipped).float().mean().item(),
    )


shortcut = train(x_train, y_train)
robust = train(random_train, y_train)
shortcut_scores = evaluate(shortcut)
robust_scores = evaluate(robust)
for name, (same, flipped, changed) in [
    ("训练标记相关", shortcut_scores),
    ("训练标记随机", robust_scores),
]:
    print(
        f"{name} | 同向准确率 {same:.1%} | 反向准确率 {flipped:.1%} | 翻转预测 {changed:.1%}"
    )

assert shortcut_scores[0] > 0.95 and robust_scores[1] > 0.9
assert robust_scores[1] > shortcut_scores[1] + 0.3

with tempfile.TemporaryDirectory() as tmp:
    checkpoint = Path(tmp) / "weights.pt"
    torch.save(robust.state_dict(), checkpoint)
    restored = make_model()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True))
    restored.eval()
    with torch.inference_mode():
        torch.testing.assert_close(robust(flip_test), restored(flip_test))
print("保存/加载后的测试 logits 一致")
