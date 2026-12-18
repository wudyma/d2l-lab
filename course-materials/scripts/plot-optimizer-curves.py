"""Regenerate the two-seed learning-rate comparison from validation logs."""

import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parents[1]
data = runpy.run_path(str(root / "snippets/pytorch-11-optimizer-curves.py"))
figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10.4, 4.0))
figure.subplots_adjust(left=0.09, right=0.97, bottom=0.25, top=0.84, wspace=0.12)
for ax, (method, rates) in zip(axes, data["RATES"].items(), strict=True):
    for index, rate in enumerate(rates):
        color, marker = [("#09687f", "o"), ("#a54519", "s")][index]
        for seed, style in zip(data["SEEDS"], ("-", "--"), strict=True):
            steps, losses = zip(*data["histories"][method, rate, seed], strict=True)
            ax.plot(
                steps,
                losses,
                style,
                color=color,
                marker=marker,
                linewidth=1.8,
                markersize=4,
                label=f"{'Lower' if index == 0 else 'Higher'} LR · seed {seed}",
            )
    ax.set_title(f"{method}\nLearning rates {rates[0]:g} and {rates[1]:g}", fontsize=12)
    ax.set_xlabel("Optimizer updates")
    ax.set_xticks((0, 76, 152, 228))
    ax.set_ylim(0.35, 2.5)
    ax.grid(axis="y", color="#9aa7b0", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Validation cross-entropy")
handles, labels = axes[0].get_legend_handles_labels()
figure.legend(
    handles,
    labels,
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(0.52, 0.02),
    frameon=False,
    fontsize=9,
)
figure.savefig(
    root / "public/optimizer-validation-curves.png", dpi=170, facecolor="white"
)
