"""Run all models using identical training and evaluation protocols."""

from pathlib import Path

from fashion_mnist.checkpoint import write_json

from .config import ARCHITECTURES, Config
from .inference import evaluate_checkpoint
from .report import render
from .training import train


def run_demo(folder, epochs=24, *, resume=False, verbose=True):
    folder = Path(folder)
    if not resume and folder.exists() and any(folder.iterdir()):
        raise FileExistsError(
            "use --resume to continue a demo, or choose a new directory"
        )
    results = []
    for name in ARCHITECTURES:
        run = folder / name
        train(
            run,
            Config(architecture=name, epochs=epochs),
            resume=resume and (run / "last.pt").is_file(),
            verbose=verbose,
        )
        result = evaluate_checkpoint(run / "best.pt")
        write_json(result, run / "test.json")
        results.append(result)
        print(
            f"{name:12}  best epoch {result['epoch']:2}  test F1 {result['macro_f1']:.3f}  shuffled {result['shuffled_macro_f1']:.3f}",
            flush=True,
        )
    write_json(results, folder / "comparison.json")

    render(folder, results)
    print(folder / "report.html")
    return results
