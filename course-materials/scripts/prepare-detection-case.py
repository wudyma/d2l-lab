"""Run YOLOX-Nano on a small, deterministic COCO 2017 validation subset."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

SCENES = {
    "road": {"car", "truck", "bus", "motorcycle", "bicycle"},
    "pets": {"cat", "dog"},
    "tabletop": {"cup", "bottle", "bowl", "wine glass", "dining table"},
}
SIDE = 416
SCORE_FLOOR = 0.08


def choose_images(data, categories):
    annotations = defaultdict(list)
    for target in data["annotations"]:
        annotations[target["image_id"]].append(target)
    images = sorted(data["images"], key=lambda image: image["id"])
    seen = set()
    for scene, scene_tags in SCENES.items():
        count = 0
        for image in images:
            key = image["id"]
            rows = annotations[key]
            tags = {categories[entry["category_id"]] for entry in rows}
            if (
                key in seen
                or not 3 <= len(rows) <= 12
                or any(entry["iscrowd"] for entry in rows)
            ):
                continue
            if len(tags) < 2 or not scene_tags & tags:
                continue
            seen.add(key)
            yield scene, image, sorted(rows, key=lambda entry: entry["id"])
            count += 1
            if count == 4:
                break


def predict(model, path, size, class_ids):
    width, height = size
    scale = SIDE / max(width, height)
    with Image.open(path) as image:
        if image.size != (width, height):
            raise ValueError(f"{path} dimensions {image.size} differ from COCO {size}")
        resize = image.convert("RGB").resize(
            (int(width * scale), int(height * scale)), Image.Resampling.BILINEAR
        )
        pixels = np.asarray(resize)
    canvas = np.full((SIDE, SIDE, 3), 114, dtype=np.float32)
    canvas[: pixels.shape[0], : pixels.shape[1]] = pixels[:, :, ::-1]  # RGB to BGR
    inputs = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None])
    output = model.run(None, {model.get_inputs()[0].name: inputs})[0][0]

    grid, stride = [], []
    for step in (8, 16, 32):
        yy, xx = np.mgrid[: SIDE // step, : SIDE // step]
        grid.extend(zip(xx.ravel(), yy.ravel(), strict=True))
        stride.extend([step] * xx.size)
    stride = np.asarray(stride)[:, None]
    center = (output[:, :2] + np.asarray(grid)) * stride
    half_size = np.exp(output[:, 2:4]) * stride / 2
    boxes = np.concatenate((center - half_size, center + half_size), axis=1) / scale
    boxes = np.clip(boxes, 0, [width, height, width, height])
    scores = output[:, 4, None] * output[:, 5:]
    best_class = scores.argmax(axis=1)

    candidates = []
    for anchor, label in enumerate(best_class):
        score = float(scores[anchor, label])
        x1, y1, x2, y2 = boxes[anchor]
        if score >= SCORE_FLOOR and x2 > x1 and y2 > y1:
            candidates.append(
                [
                    anchor,
                    class_ids[label],
                    round(score, 6),
                    [round(float(value), 2) for value in (x1, y1, x2, y2)],
                ]
            )
    return candidates


def target_records(annotations):
    rows = []
    for a in annotations:
        x, y, width, height = a["bbox"]
        box = [round(value, 2) for value in (x, y, x + width, y + height)]
        rows.append([a["id"], a["category_id"], box])
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("annotations", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("images", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = json.loads(args.annotations.read_text(encoding="utf-8"))
    categories = {
        row["id"]: row["name"]
        for row in sorted(data["categories"], key=lambda row: row["id"])
    }
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    model = ort.InferenceSession(
        args.model, sess_options=options, providers=["CPUExecutionProvider"]
    )
    samples = []
    for scene, image, targets in choose_images(data, categories):
        size = (image["width"], image["height"])
        candidates = predict(
            model, args.images / image["file_name"], size, list(categories)
        )
        samples.append(
            {
                "id": image["id"],
                "scene": scene,
                "file": image["file_name"],
                "size": size,
                "targets": target_records(targets),
                "candidates": candidates,
            }
        )
        print(scene, image["id"], len(targets), len(candidates))
    assert len(samples) == 12
    header = {
        "model": "YOLOX-Nano ONNX 0.1.1rc0",
        "model_sha256": sha256(args.model.read_bytes()).hexdigest(),
        "annotations_sha256": sha256(args.annotations.read_bytes()).hexdigest(),
        "score_floor": SCORE_FLOOR,
        "categories": categories,
    }
    readable_samples = ",\n".join(
        json.dumps(sample, separators=(",", ":")) for sample in samples
    )
    document = (
        json.dumps(header, indent=2)[:-2]
        + ',\n  "images": [\n'
        + readable_samples
        + "\n  ]\n}\n"
    )
    args.output.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
