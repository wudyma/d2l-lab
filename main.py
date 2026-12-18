"""Run with uv run main.py from this project directory."""

import sys

import matplotlib.pyplot as plt
import numpy as np


def plot():
    x = np.random.randint(0, 100, 100)
    y = x**2
    plt.plot(x, y)


def mse(prediction: np.ndarray, target: np.ndarray) -> float:
    """Return mean squared error; reject accidental broadcasting and empty data."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have the same shape")
    if target.size == 0:
        raise ValueError("at least one target is required")
    return float(np.mean((prediction - target) ** 2))


def main() -> None:
    target = np.array([9.0, 11.0])
    baseline = np.array([4.0, 4.0])
    print(f"Python: {sys.executable}")
    print(f"NumPy: {np.__version__}")
    print(f"Baseline MSE: {mse(baseline, target)}")


if __name__ == "__main__":
    main()
