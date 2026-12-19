#!/usr/bin/env python3
"""Plot the distance error of the tracks against the distance of the object."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate import CLASSES, SPLITS, distance_samples

COLORS = ["#257de0", "#f47230", "#00b894"]
MIN_SAMPLES = 30  # Fewer labels than this say little about a bin.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default="/data/kitti")
    parser.add_argument("--split", choices=SPLITS, default="test")
    args = parser.parse_args()
    samples = distance_samples(args.root, args.results, "tracks",
                               [f"{s:04d}" for s in SPLITS[args.split]], 0.0)
    samples = samples[~np.isnan(samples[:, 2])]

    plt.rcParams.update({"font.size": 10, "text.color": "#191919", "axes.edgecolor": "#c2c2c2",
                         "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.labelcolor": "#666666"})
    figure, axis = plt.subplots(figsize=(7.5, 4), dpi=160)
    edges = np.arange(0, 80, 10)
    for c, (cls, color) in enumerate(zip(CLASSES, COLORS)):
        s = samples[samples[:, 0] == c]
        x, y = [], []
        for low, high in zip(edges[:-1], edges[1:]):
            error = np.abs(s[(s[:, 1] >= low) & (s[:, 1] < high), 2])
            if len(error) >= MIN_SAMPLES:
                x.append((low + high) / 2)
                y.append(np.median(error))
        axis.plot(x, y, color=color, linewidth=2, marker="o", markersize=7,
                  markeredgecolor="white", label=cls)
        axis.annotate(cls, (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points", va="center")
    axis.set(xlim=(0, 75), ylim=(0, None), xlabel="Distance to the object [m]",
             ylabel="Median distance error [m]")
    axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper right", labelcolor="#666666")
    figure.tight_layout()
    figure.savefig(args.output)


if __name__ == "__main__":
    main()
