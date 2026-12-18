"""Export a standalone, offline classroom view with real model outputs."""

import json
from pathlib import Path

import torch

from fashion_mnist.checkpoint import atomic_write

from .data import prepare_data, time_shuffle
from .inference import Predictor


def examples(labels, predictions):
    # Include every class and a contrasting example where possible.
    disagreement = predictions.ne(predictions[0]).any(0)
    mistakes = predictions.eq(labels).logical_not().all(0)
    indices = []
    for label in labels.unique():
        group = labels == label
        for mask in (group, group & disagreement, group & mistakes):
            if mask.any():
                indices.append(int(mask.nonzero()[0, 0]))
    return sorted(set(indices))


@torch.inference_mode()
def render(folder, results):
    data = prepare_data()
    test = data.test
    models = [Predictor(folder / r["architecture"] / "best.pt") for r in results]
    preds = torch.stack([p.logits(test.windows).argmax(1) for p in models])
    shuffled = time_shuffle(test.windows)
    changed = torch.stack([p.logits(shuffled).argmax(1) for p in models]) != preds
    # Start with a paired contrast, selected for teaching only, never for scoring.
    contrast = (preds == test.labels).all(0) & changed[:2].all(0) & ~changed[2:].any(0)
    featured = [int(contrast.nonzero()[0, 0])] if contrast.any() else []
    if changed[2].any():
        featured.append(int(changed[2].nonzero()[0, 0]))
    indices = list(dict.fromkeys(featured + examples(test.labels, preds)))
    histories = []
    for result in results:
        path = folder / result["architecture"] / "metrics.jsonl"
        histories.append(
            [json.loads(line)["val_macro_f1"] for line in path.read_text().splitlines()]
        )
    cases = []
    for i in indices:
        cases.append(
            {
                "index": i,
                "person": int(test.subjects[i]),
                "label": int(test.labels[i]),
                "views": [],
            }
        )
    for raw in (test.windows, shuffled):
        batch = raw[indices]
        values = data.normalize(batch)
        probabilities = torch.stack([p.logits(batch).softmax(-1) for p in models], 1)
        _, states = models[0].model(values, inspect=True)
        _, weights = models[2].model(values, inspect=True)
        for j, case in enumerate(cases):
            case["views"].append(
                {
                    "signals": batch[j].T.tolist(),
                    "prob": probabilities[j].tolist(),
                    "states": states[j].T.double().numpy().round(4).tolist(),
                    "attention": weights[j].double().numpy().round(6).tolist(),
                }
            )
    payload = {
        "results": results,
        "cases": cases,
        "curves": histories,
        "counts": [len(s.labels) for s in (data.train, data.val, test)],
    }
    template = Path(__file__).with_name("classroom.html").read_text(encoding="utf8")
    html = template.replace(
        "/*EXPERIMENT*/", json.dumps(payload, separators=(",", ":"), allow_nan=False)
    )
    atomic_write(folder / "report.html", lambda stream: stream.write(html.encode()))
