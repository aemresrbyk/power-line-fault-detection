"""The two charts of the README.

The cross-validation scores are read from the saved output of notebook 03. The test
scores come from notebook 02 and confidence.py, the Kaggle scores from Kaggle.
No competition data is needed.

    python scripts/figures.py        writes images/scores.png and images/attempts.png
"""
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parents[1]
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9a9a9a"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "axes.edgecolor": GRID, "font.family": ["Arial", "DejaVu Sans"]})

# MCC and 95% range on the own test part
TEST = {"One-number rule": (0.375, 0.259, 0.479), "Boosted trees": (0.564, 0.415, 0.694), "Neural network": (0.619, 0.498, 0.720)}
KAGGLE = {"Improved model,\nprivate score": 0.66428, "Improved model,\npublic score": 0.63815}

NAMES = {
    "rule: number of spikes": "One-number rule",
    "trees of part 2": "First boosted trees",
    "network of part 2": "First neural network",
    "trees + cleaned spikes": "Trees + cleaned spikes",
    "trees + spike shape": "Trees + spike shape",
    "trees + position on the wave": "Trees + position on the wave",
    "trees + frequency bands": "Trees + frequency bands",
    "trees + three wires together": "Trees + three wires together",
    "LightGBM, best numbers": "LightGBM, same numbers",
    "LightGBM, all numbers": "LightGBM, all numbers",
    "network + three wires together": "Network + three wires together",
    "network + focal loss": "Network + focal loss",
    "network + mirrored signals": "Network + mirrored signals",
    "network and trees combined": "Network and LightGBM combined",
}


def read_attempts():
    """Fold scores of every attempt, and whether it was kept (None for the starting points)."""
    notebook = json.loads((ROOT / "notebooks/03_improve_model.ipynb").read_text())
    text = "".join("".join(o.get("text", "")) for c in notebook["cells"] for o in c.get("outputs", []))
    found = {}
    for name, folds, rest in re.findall(r"^(.+?): MCC [\d.]+, folds ((?:[\d.]+ ?){5})(.*)$", text, re.M):
        found[NAMES[name]] = np.array(folds.replace(",", "").split(), float), "KEPT" in rest if "->" in rest else None
    assert len(found) == len(NAMES)
    return {name: found[name] for name in NAMES.values()}


def clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def scores_figure(attempts):
    cv = {"One-number rule": "One-number rule", "Boosted trees": "First boosted trees",
          "Neural network": "First neural network", "Improved model": "LightGBM, same numbers"}
    panels = [("Own test part", "1,743 signals, opened once\nline: 95% range", TEST),
              ("Cross-validation", "6,969 other signals, also used for choices\nline: lowest to highest fold",
               {k: (attempts[v][0].mean(), attempts[v][0].min(), attempts[v][0].max()) for k, v in cv.items()}),
              ("Kaggle test set", "20,337 signals, not used for any choice\none late submission", KAGGLE)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), sharex=True)
    for ax, (title, note, rows) in zip(axes, panels):
        for i, (name, value) in enumerate(rows.items()):
            color = ORANGE if name in KAGGLE or name == "Improved model" else BLUE
            middle, low, high = value if isinstance(value, tuple) else (value, value, value)
            ax.plot([low, high], [i, i], color=color, linewidth=2, alpha=0.55, solid_capstyle="round")
            ax.plot(middle, i, "o", color=color, markersize=10, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(middle, i - 0.24, f"{middle:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=11)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_ylim(3.5, -0.7)
        ax.set_xlim(0, 1)
        ax.set_xlabel("MCC")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12.5, pad=38)
        ax.text(0, 1.03, note, transform=ax.transAxes, color=SOFT, fontsize=9.5, va="bottom")
        clean(ax)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(ROOT / "images/scores.png", dpi=160, facecolor="white")


def attempts_figure(attempts):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    looks = {None: (GREY, "starting point"), True: (BLUE, "kept"), False: (ORANGE, "not kept")}
    for i, (name, (folds, kept)) in enumerate(attempts.items()):
        color = looks[kept][0]
        ax.plot(folds, [i] * 5, "o", color=color, markersize=5, alpha=0.4, markeredgewidth=0)
        ax.plot(folds.mean(), i, "D" if kept is False else "o", color=color, markersize=10, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(0.81, i, f"{folds.mean():.3f}", va="center", ha="left", fontweight="bold" if name == "LightGBM, same numbers" else "normal")
    for kept, (color, label) in looks.items():
        ax.plot([], [], "D" if kept is False else "o", color=color, markersize=9, linestyle="none", label=label)
    ax.set_yticks(range(len(attempts)), attempts)
    ax.set_ylim(len(attempts) - 0.4, -0.6)
    ax.set_xlim(0.3, 0.86)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("MCC in cross-validation (large mark: average, small dots: the five folds)")
    clean(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "images/attempts.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    attempts = read_attempts()
    scores_figure(attempts)
    attempts_figure(attempts)
    for name, (folds, kept) in attempts.items():
        print(f"{name:34s}{folds.mean():.3f}")
