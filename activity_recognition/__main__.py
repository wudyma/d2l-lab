"""Run one experiment, or reproduce the entire classroom comparison."""

import argparse
from datetime import datetime
from pathlib import Path

import torch

from fashion_mnist.checkpoint import write_json

from .benchmark import run_demo
from .config import ARCHITECTURES, Config
from .data import CLASS_NAMES, prepare_data
from .inference import Predictor, evaluate_checkpoint, read_window
from .training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser(
        "demo", help="train, test and compare four architectures"
    )
    fit = commands.add_parser("train", help="train one classifier")
    for cmd in (fit, demo):
        cmd.add_argument("--run-dir", type=Path)
        cmd.add_argument("--epochs", type=int)
        cmd.add_argument("--resume", action="store_true")
    fit.add_argument("--architecture", choices=ARCHITECTURES)
    fit.add_argument("--seed", type=int)
    fit.add_argument("--batch-size", type=int)
    fit.add_argument("--lr", type=float)
    fit.add_argument("--stop-after", type=int)
    test = commands.add_parser("test", help="evaluate a saved checkpoint")
    test.add_argument("--output", type=Path)
    predict = commands.add_parser("predict", help="classify one raw sensor window")
    for cmd in (test, predict):
        cmd.add_argument("--checkpoint", type=Path, required=True)
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--window", type=Path, help="64 rows, six columns CSV without header or .npy"
    )
    source.add_argument("--index", type=int, help="zero-based test window")
    predict.add_argument("--top-k", type=int, choices=range(1, 7), default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command in ("train", "demo"):
        if args.resume and not args.run_dir:
            parser.error("--resume requires --run-dir")
        folder = args.run_dir or Path("outputs") / datetime.now().strftime(
            "har-%Y%m%d-%H%M%S-%f"
        )
        print(folder, flush=True)
        if args.command == "demo":
            run_demo(
                folder,
                args.epochs if args.epochs is not None else 24,
                resume=args.resume,
            )
        else:
            options = {
                k: v
                for k, v in vars(args).items()
                if k in Config.__dataclass_fields__ and v is not None
            }
            if args.resume and options:
                parser.error(
                    "resume reads hyperparameters from last.pt, omit training options"
                )
            train(
                folder,
                None if args.resume else Config(**options),
                resume=args.resume,
                stop_after=args.stop_after,
            )
    elif args.command == "test":
        result = evaluate_checkpoint(args.checkpoint)
        target = args.output or args.checkpoint.with_name("test.json")
        if target.suffix != ".json":
            parser.error("test output must be a JSON file")
        write_json(result, target)
        print(result)
    else:
        predictor = Predictor(args.checkpoint)
        if args.window:
            window = read_window(args.window)
        else:
            test = prepare_data().test
            if not 0 <= args.index < len(test.labels):
                parser.error("test index out of range")
            window = test.windows[args.index]
            print("true label", CLASS_NAMES[test.labels[args.index]])
        for label, p in predictor.predict(window, args.top_k):
            print(f"{label:12} {p:7.2%}")


if __name__ == "__main__":
    main()
