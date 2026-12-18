"""Rebuild the two teaching subsets from locally downloaded official archives."""

import argparse
import gzip
from hashlib import md5
from io import BytesIO
from pathlib import Path
from struct import unpack_from
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FASHION_MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def read_idx(directory, name):
    archive = (directory / name).read_bytes()
    if md5(archive, usedforsecurity=False).hexdigest() != FASHION_MD5[name]:
        raise ValueError(f"{name}: source checksum did not match the published MD5")
    raw = gzip.decompress(archive)
    magic, count = unpack_from(">II", raw)
    if magic == 2049:
        return np.frombuffer(raw, dtype=np.uint8, offset=8, count=count)
    if magic == 2051:
        rows, cols = unpack_from(">II", raw, offset=8)
        return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, cols)
    raise ValueError(f"Unknown IDX type: {magic}")


def fashion(directory, output):
    rng = np.random.default_rng(711)
    result = {}
    for kind in ("train", "t10k"):
        images = read_idx(directory, f"{kind}-images-idx3-ubyte.gz")
        labels = read_idx(directory, f"{kind}-labels-idx1-ubyte.gz")
        rows = np.stack(
            [rng.permutation(np.flatnonzero(labels == label)) for label in range(10)]
        )
        splits = (
            [("train", rows[:, :500]), ("val", rows[:, 500:600])]
            if kind == "train"
            else [("test", rows[:, :100])]
        )
        for split, selected in splits:
            selected = np.sort(selected.ravel()).astype(np.int32)
            result[f"{split}_images"] = images[selected]
            result[f"{split}_labels"] = labels[selected]
            result[f"{split}_rows"] = selected
    np.savez_compressed(output / "fashion-mnist-course.npz", **result)


def activity(source, output):
    result = {}
    with ZipFile(source) as outer:
        inner = BytesIO(outer.read("UCI HAR Dataset.zip"))
    with ZipFile(inner) as archive:

        def read(name, dtype):
            with archive.open(name) as stream:
                return np.loadtxt(stream, dtype=dtype)

        for split in ("train", "test"):
            base = f"UCI HAR Dataset/{split}"

            subjects = read(f"{base}/subject_{split}.txt", np.uint8)
            labels = read(f"{base}/y_{split}.txt", np.uint8) - 1
            groups = {
                (subject, label)
                for subject, label in zip(subjects, labels, strict=True)
            }
            selected = []
            for subject, label in sorted(groups):
                rows = np.flatnonzero((subjects == subject) & (labels == label))
                selected.extend(
                    rows[np.linspace(0, len(rows) - 1, min(12, len(rows)), dtype=int)]
                )
            selected = np.sort(np.asarray(selected, dtype=np.int32))
            sensors = []
            for sensor in ("total_acc", "body_gyro"):
                for axis in "xyz":
                    signal = read(
                        f"{base}/Inertial Signals/{sensor}_{axis}_{split}.txt",
                        np.float32,
                    )
                    pooled = signal[selected].reshape(-1, 64, 2).mean(axis=-1)
                    sensors.append(pooled.astype(np.float16))
            result[f"{split}_windows"] = np.stack(sensors, axis=-1)
            result[f"{split}_labels"] = labels[selected]
            result[f"{split}_subjects"] = subjects[selected]
            result[f"{split}_rows"] = selected
    np.savez_compressed(output / "uci-har-course.npz", **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "archives",
        type=Path,
        help="Directory with the four Fashion-MNIST IDX gzip files and har.zip",
    )
    cli.add_argument("--output", type=Path, default=ROOT / "datasets")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fashion(args.archives, args.output)
    activity(args.archives / "har.zip", args.output)
