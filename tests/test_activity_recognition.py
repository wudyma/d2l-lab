"""Offline checks on the same course subset used by the classroom lab."""

import json

import numpy as np
import pytest
import torch

from activity_recognition import (
    Config,
    Predictor,
    build_model,
    evaluate_checkpoint,
    prepare_data,
    train,
)
from activity_recognition.checkpoint import load_checkpoint
from activity_recognition.config import ARCHITECTURES
from activity_recognition.data import time_shuffle
from activity_recognition.inference import read_window
from activity_recognition.training import scores


@pytest.fixture(scope="module", autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_subjects_and_statistics():
    data = prepare_data()
    groups = [set(s.subjects.tolist()) for s in (data.train, data.val, data.test)]
    assert list(map(len, groups)) == [17, 4, 9]
    assert len(set.union(*groups)) == 30
    x = data.normalize(data.train.windows)
    torch.testing.assert_close(x.mean((0, 1)), torch.zeros(6), atol=1e-6, rtol=0)
    torch.testing.assert_close(x.std((0, 1), correction=0), torch.ones(6))


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_forward_and_permutation(arch):
    x = torch.randn(5, 64, 6)
    model = build_model(Config(architecture=arch))
    logits, detail = model(x, inspect=True)
    torch.testing.assert_close(logits, model(x))
    assert logits.shape == (5, 6)
    if arch in ("rnn", "gru"):
        assert detail.shape == (5, 64, 24)
    else:
        assert detail.shape == (5, 4, 64, 64)
        torch.testing.assert_close(detail.sum(-1), torch.ones(5, 4, 64))
    if arch == "no_position":
        torch.testing.assert_close(logits, model(time_shuffle(x)))


def test_scoring():
    labels = torch.tensor([0, 0, 1, 2, 3, 4, 5])
    result = scores(labels, torch.tensor([1, 0, 1, 2, 3, 4, 5]))
    assert result["accuracy"] == pytest.approx(6 / 7)
    assert result["macro_f1"] == pytest.approx((4 + 4 / 3) / 6)
    assert result["confusion"][0] == [1, 1, 0, 0, 0, 0]


@pytest.mark.parametrize("arch", ["rnn", "transformer"])
def test_resume_and_prediction(tmp_path, arch):
    folder = tmp_path / "split"
    cfg = Config(architecture=arch, epochs=2)
    full = train(tmp_path / "full", cfg, verbose=False)
    train(folder, cfg, stop_after=1, verbose=False)
    with pytest.raises(FileExistsError):
        train(folder, cfg)
    with pytest.raises(ValueError, match="original config"):
        train(folder, Config(epochs=3), resume=True)
    assert train(folder, resume=True, verbose=False) == full
    for name in ("best.pt", "last.pt"):
        saved = load_checkpoint(folder / name)
        reference = load_checkpoint(tmp_path / "full" / name)
        for key, value in saved["model_state"].items():
            assert torch.equal(value, reference["model_state"][key])
    assert (
        json.loads((folder / "split.json").read_text())["sha256"]
        == prepare_data().sha256
    )
    best = folder / "best.pt"
    p = Predictor(best)
    data = prepare_data()
    assert p.state["val_macro_f1"] == max(r["val_macro_f1"] for r in full)
    torch.testing.assert_close(
        p.logits(data.test.windows[:2]), p.model(data.normalize(data.test.windows[:2]))
    )
    x = data.test.windows[5]
    np.savetxt(tmp_path / "one.csv", x.numpy(), delimiter=",")
    assert p.predict(read_window(tmp_path / "one.csv")) == p.predict(x)
    with pytest.raises(ValueError, match="finite"):
        p.predict(torch.full_like(x, torch.nan))
    with pytest.raises(ValueError, match="finite"):
        p.predict(x.T)
    result = evaluate_checkpoint(best)
    assert sum(map(sum, result["confusion"])) == len(data.test.labels)
    assert len(result["subject_accuracy"]) == 9


def test_offline_demo_and_replay(tmp_path):
    from activity_recognition.benchmark import run_demo

    folder = tmp_path / "har"
    results = run_demo(folder, epochs=1, verbose=False)
    assert [r["architecture"] for r in results] == list(ARCHITECTURES)
    assert results[-1]["changed_predictions"] == 0
    page = (folder / "report.html").read_text()
    assert "/*EXPERIMENT*/" not in page
    payload = json.loads(page.split("const data=", 1)[1].split(";", 1)[0])
    assert payload["counts"] == [1224, 288, 648]
    assert sorted({s["label"] for s in payload["cases"]}) == list(range(6))
    assert run_demo(folder, epochs=1, resume=True, verbose=False) == results
