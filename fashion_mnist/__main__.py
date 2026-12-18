"""Run from the project root with python -m fashion_mnist."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from .checkpoint import load_checkpoint, write_json
from .config import Config
from .data import prepare_test_loader
from .inference import Predictor
from .training import evaluate, train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible Fashion-MNIST MLP and CNN experiments"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train or resume at an epoch boundary")
    training.add_argument("--run-dir", default=Config().run_dir)
    training.add_argument("--data-dir")
    for field in ("epochs", "batch_size", "num_workers", "hidden_dim", "seed"):
        training.add_argument("--" + field.replace("_", "-"), type=int)
    training.add_argument("--architecture", choices=("mlp", "cnn"))
    training.add_argument("--augment", action=argparse.BooleanOptionalAction)
    training.add_argument("--resume", action="store_true")
    training.add_argument("--stop-after", type=int)
    training.add_argument("--no-download", action="store_true")
    testing = commands.add_parser(
        "test", help="evaluate best.pt on the official test set"
    )
    testing.add_argument("--checkpoint", required=True, type=Path)
    testing.add_argument("--data-dir")
    testing.add_argument("--no-download", action="store_true")
    testing.add_argument(
        "--shift-pixels",
        type=int,
        default=0,
        help="also test paired image translations",
    )
    prediction = commands.add_parser("predict", help="classify an external image")
    prediction.add_argument("--checkpoint", required=True, type=Path)
    prediction.add_argument("--image", required=True, type=Path)
    prediction.add_argument("--top-k", type=int, default=3)
    for subparser in (training, testing, prediction):
        subparser.add_argument(
            "--device", default="auto", help="auto, cpu, cuda, or mps"
        )
    args = parser.parse_args()

    if args.command == "train":
        values = asdict(Config())
        if args.resume:
            values.update(load_checkpoint(Path(args.run_dir) / "last.pt")["config"])
        for name in values:
            value = getattr(args, name, None)
            if value is not None:
                values[name] = value
        result = train(
            Config(**values),
            device=args.device,
            resume=args.resume,
            stop_after=args.stop_after,
            download=not args.no_download,
        )
        print(f"completed epochs: {len(result.history)}; artifacts: {args.run_dir}")
    elif args.command == "test":
        predictor = Predictor(args.checkpoint, args.device)
        cfg = predictor.config
        if args.data_dir is not None:
            cfg = replace(cfg, data_dir=args.data_dir)
        loader = prepare_test_loader(
            cfg,
            predictor.preprocessing,
            predictor.device,
            download=not args.no_download,
        )
        metrics = evaluate(
            predictor.model,
            loader,
            predictor.device,
            with_confusion=True,
            shift_pixels=args.shift_pixels,
            shift_seed=cfg.seed,
            preprocessing=predictor.preprocessing,
        )
        report = {"checkpoint": str(args.checkpoint.resolve()), **metrics}
        write_json(report, args.checkpoint.parent / "test.json")
        print(json.dumps(report, indent=2))
    else:
        predictions = Predictor(args.checkpoint, args.device).predict_image(
            args.image, top_k=args.top_k
        )
        print(json.dumps(predictions, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
