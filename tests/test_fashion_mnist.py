"""Exercise replay and inference without network or downloaded data."""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2

from fashion_mnist import Config, Predictor, evaluate, prepare_data, train
from fashion_mnist.checkpoint import load_checkpoint, save_checkpoint
from fashion_mnist.data import build_transform, shift_images
from fashion_mnist.training import train_one_epoch


class TinyFashionMNIST:
    def __init__(self, root, train=True, download=False, transform=None):
        self.transform = transform
        self.targets = torch.arange(10).repeat_interleave(8 if train else 2)
        self.data = torch.randint(
            0,
            256,
            (len(self.targets), 28, 28),
            dtype=torch.uint8,
            generator=torch.Generator().manual_seed(123 if train else 456),
        )

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = Image.fromarray(self.data[index].numpy())
        return (self.transform(image) if self.transform else image), int(
            self.targets[index]
        )


@pytest.fixture(autouse=True)
def local_data(monkeypatch):
    monkeypatch.setattr("fashion_mnist.data.datasets.FashionMNIST", TinyFashionMNIST)
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


def config(tmp_path, **kwargs):
    return Config(
        run_dir=str(tmp_path / "run"),
        epochs=3,
        patience=5,
        hidden_dim=16,
        batch_size=13,
        eval_batch_size=9,
        **kwargs,
    )


def assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_nested_equal(a, b)
    else:
        assert left == right


def test_split_and_statistics_only_use_training_subset(tmp_path):
    cfg = config(tmp_path)
    data = prepare_data(cfg, download=False)
    a, b = data.state["train_indices"], data.state["val_indices"]
    assert not set(a.tolist()) & set(b.tolist())
    assert sorted(a.tolist() + b.tolist()) == list(range(80))
    assert torch.bincount(data.val.dataset.dataset.targets[b]).tolist() == [1] * 10
    pixels = data.train.dataset.dataset.data[a].double() / 255
    preprocessing = data.state["preprocessing"]
    assert preprocessing["mean"] == pytest.approx(pixels.mean().item())
    assert preprocessing["std"] == pytest.approx(pixels.std(correction=0).item())
    # Merely inspecting validation must not advance training's generator.
    before = data.generators["train"].get_state().clone()
    next(iter(data.val))
    assert torch.equal(before, data.generators["train"].get_state())


@pytest.mark.parametrize("augment", [False, True])
def test_batch_preprocessing_matches_legacy_pil_path(tmp_path, augment):
    data = prepare_data(config(tmp_path, augment=augment), download=False)
    subset = data.train.dataset
    preprocessing = data.state["preprocessing"]
    raw = TinyFashionMNIST(None)
    operations = [v2.ToImage()]
    if augment:
        operations.append(v2.RandomCrop(28, padding=2))
    operations.extend(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize([preprocessing["mean"]], [preprocessing["std"]]),
        ]
    )
    legacy_transform = v2.Compose(operations)
    indices = [0, 5, 9, 3]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        batch = subset.__getitems__(indices)
        torch.manual_seed(17)
        for (image, label), index in zip(batch, indices, strict=True):
            pil, expected_label = raw[subset.indices[index]]
            assert label == expected_label
            assert torch.equal(image, legacy_transform(pil))


@pytest.mark.parametrize(
    ("num_workers", "architecture"), [(0, "mlp"), (2, "mlp"), (0, "cnn")]
)
def test_resume_matches_uninterrupted_training(tmp_path, num_workers, architecture):
    cfg = config(
        tmp_path, num_workers=num_workers, architecture=architecture, augment=True
    )
    full_cfg = replace(cfg, run_dir=str(tmp_path / "full"))
    train(full_cfg, device="cpu", download=False)
    train(cfg, device="cpu", stop_after=1, download=False)
    # Pretend a crash left a duplicate/uncommitted metric row.
    with (cfg.output / "metrics.jsonl").open("a") as stream:
        stream.write('{"epoch":999}\n')
    train(cfg, device="cpu", resume=True, download=False)
    full = load_checkpoint(full_cfg.output / "last.pt")
    resumed = load_checkpoint(cfg.output / "last.pt")
    for key in (
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "rng_state",
        "bad_epochs",
        "data_state",
        "epoch",
    ):
        assert_nested_equal(full[key], resumed[key])
    assert_nested_equal(full["best"]["model_state"], resumed["best"]["model_state"])
    for expected, actual in zip(full["history"], resumed["history"], strict=True):
        assert {k: v for k, v in expected.items() if k != "seconds"} == {
            k: v for k, v in actual.items() if k != "seconds"
        }
    rows = [
        json.loads(line)
        for line in (cfg.output / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["epoch"] for row in rows] == [1, 2, 3]


def test_best_exists_at_zero_accuracy_and_early_stop_survives_resume(
    tmp_path, monkeypatch
):
    cfg = replace(config(tmp_path), epochs=5, patience=2)
    monkeypatch.setattr(
        "fashion_mnist.training.evaluate",
        lambda *a, **k: {
            "loss": 2.0,
            "accuracy": 0.0,
            "samples": 10,
        },
    )
    train(cfg, device="cpu", stop_after=2, download=False)
    result = train(cfg, device="cpu", resume=True, download=False)
    assert len(result.history) == 3
    assert load_checkpoint(cfg.output / "best.pt")["epoch"] == 1
    assert load_checkpoint(cfg.output / "last.pt")["bad_epochs"] == 2
    assert len(train(cfg, device="cpu", resume=True, download=False).history) == 3


def test_resume_recovers_best_and_rejects_changed_schedule_or_overwrite(tmp_path):
    cfg = config(tmp_path)
    train(cfg, device="cpu", stop_after=1, download=False)
    with pytest.raises(FileExistsError):
        train(cfg, device="cpu", download=False)
    with pytest.raises(ValueError, match="epochs"):
        train(replace(cfg, epochs=10), device="cpu", resume=True, download=False)
    with pytest.raises(ValueError, match="architecture"):
        train(
            replace(cfg, architecture="cnn"), device="cpu", resume=True, download=False
        )
    legacy = load_checkpoint(cfg.output / "last.pt")
    del legacy["config"]["architecture"]
    expected = legacy["best"]
    del expected["config"]["architecture"]
    save_checkpoint(legacy, cfg.output / "last.pt")
    (cfg.output / "best.pt").unlink()
    train(cfg, device="cpu", resume=True, stop_after=1, download=False)
    assert_nested_equal(expected, load_checkpoint(cfg.output / "best.pt"))
    assert Predictor(cfg.output / "best.pt", device="cpu").config.architecture == "mlp"


@pytest.mark.parametrize("channels", [12, 24, 32])
def test_legacy_cnn_width_survives_prediction_and_resume(tmp_path, channels):
    cfg = config(tmp_path, architecture="cnn", cnn_channels=channels)
    result = train(cfg, device="cpu", stop_after=1, download=False)
    best_path = cfg.output / "best.pt"
    last_path = cfg.output / "last.pt"
    best = load_checkpoint(best_path)
    last = load_checkpoint(last_path)
    for payload in (best, last, last["best"]):
        assert payload["config"].pop("cnn_channels") == channels
    save_checkpoint(best, best_path)
    save_checkpoint(last, last_path)

    images, _ = next(iter(result.data.test))
    result.model.eval()
    with torch.no_grad():
        expected = result.model(images).softmax(1)
    torch.testing.assert_close(
        Predictor(best_path, "cpu").predict_batch(images), expected
    )
    with pytest.raises(ValueError, match="cnn_channels"):
        train(replace(cfg, cnn_channels=16), device="cpu", resume=True, download=False)
    resumed = train(
        replace(cfg, cnn_channels=None), device="cpu", resume=True, download=False
    )
    assert len(resumed.history) == cfg.epochs
    assert load_checkpoint(last_path)["config"]["cnn_channels"] == channels
    assert Predictor(best_path, "cpu").config.cnn_channels == channels


@pytest.mark.parametrize("architecture", ["mlp", "cnn"])
def test_inference_reconstructs_preprocessing_and_survives_image_roundtrip(
    tmp_path, architecture
):
    cfg = config(tmp_path, architecture=architecture)
    result = train(cfg, device="cpu", stop_after=1, download=False)
    predictor = Predictor(cfg.output / "best.pt", device="cpu")
    assert predictor.config.architecture == architecture
    raw, label = result.data.test.dataset.data[0], result.data.test.dataset.targets[0]
    image = Image.fromarray(raw.numpy())
    path = tmp_path / "garment.png"
    image.save(path)
    tensor = predictor.transform(image).unsqueeze(0)
    probabilities = predictor.predict_batch(tensor)[0]
    assert probabilities.sum().item() == pytest.approx(1)
    assert predictor.predict_image(path) == predictor.predict_image(image)
    assert predictor.predict_image(path)[0]["probability"] == pytest.approx(
        probabilities.max().item()
    )
    result.model.eval()
    with torch.inference_mode():
        torch.testing.assert_close(predictor.model(tensor), result.model(tensor))
    assert not predictor.model.training
    assert not predictor.predict_batch(tensor).requires_grad
    assert 0 <= int(label) < 10
    with pytest.raises(ValueError, match="shape"):
        predictor.predict_batch(tensor.squeeze(0))


def test_evaluation_weights_partial_batch_and_does_not_update_parameters():
    logits = torch.tensor([[3.0, 0.0], [0.0, 2.0], [0.0, 4.0]])
    targets = torch.tensor([0, 1, 0])
    loader = DataLoader(TensorDataset(logits, targets), batch_size=2)
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    before = model.weight.detach().clone()
    metrics = evaluate(model, loader, torch.device("cpu"), with_confusion=True)
    assert metrics["loss"] == pytest.approx(
        torch.nn.functional.cross_entropy(logits, targets).item()
    )
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert np.asarray(metrics["confusion_matrix"]).sum() == 3
    assert torch.equal(model.weight, before)
    assert model.weight.grad is None
    empty = DataLoader(TensorDataset(logits[:0], targets[:0]))
    with pytest.raises(ValueError, match="empty"):
        evaluate(model, empty, torch.device("cpu"))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="empty"):
        train_one_epoch(model, empty, optimizer, torch.device("cpu"))


def test_config_serializes_without_custom_pickle(tmp_path):
    cfg = config(tmp_path)
    assert Config(**json.loads(json.dumps(asdict(cfg)))) == cfg
    with pytest.raises(ValueError):
        replace(cfg, val_fraction=0)


def test_paired_translations_preserve_labels_and_report_prediction_changes():
    pixels = torch.zeros(5, 1, 28, 28, dtype=torch.uint8)
    pixels[:, :, 14, 14] = 255
    preprocessing = {"mean": 0.28, "std": 0.35}
    transform = build_transform(preprocessing)
    images = transform(pixels)
    fill = images[0, 0, 0, 0].item()
    shifted = shift_images(images[:4], torch.arange(4), 4, fill)
    expected = torch.zeros_like(pixels[:4])
    for index, (row, column) in enumerate(((10, 14), (18, 14), (14, 10), (14, 18))):
        expected[index, 0, row, column] = 255
    assert torch.equal(shifted, transform(expected))

    model = torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(784, 10, bias=False)
    )
    with torch.no_grad():
        model[1].weight.zero_()
        model[1].weight[0, 14 * 28 + 14] = 1
    loader = DataLoader(TensorDataset(images, torch.zeros(5, dtype=torch.long)), 2)
    metrics = evaluate(
        model,
        loader,
        torch.device("cpu"),
        with_confusion=True,
        shift_pixels=4,
        shift_seed=17,
        preprocessing=preprocessing,
    )
    assert metrics["accuracy"] == metrics["class_recall"]["T-shirt/top"] == 1.0
    shifted_metrics = metrics["shifted"]
    assert shifted_metrics["confusion_matrix"][0][1] == metrics["samples"] == 5
    assert shifted_metrics["class_recall"]["T-shirt/top"] == 0.0
    assert shifted_metrics["accuracy_delta"] == -1.0
    assert shifted_metrics["prediction_change_rate"] == 1.0
    assert torch.equal(images, transform(pixels))
