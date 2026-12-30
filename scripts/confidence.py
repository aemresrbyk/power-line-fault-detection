"""95% ranges for the test scores of notebook 02, from its saved scores.

Nothing is trained or chosen here. The thresholds are the ones notebook 02 picked
on the validation part. Whole measurements are drawn at random, because the three
wires of one measurement are not independent.

    python scripts/confidence.py        needs data/scores.csv from notebook 02
"""
from pathlib import Path

import numpy as np
import pandas as pd

LIMITS = {"one-number rule": ("rule", 219.75), "model on numbers": ("numbers", None), "neural network": ("network", None)}
DRAWS = 10_000


def mcc(truth, guess):
    tp, fp = np.sum(guess & truth), np.sum(guess & ~truth)
    fn, tn = np.sum(~guess & truth), np.sum(~guess & ~truth)
    below = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / below if below else 0.0


def best_threshold(truth, score):
    """The same search as in notebook 02."""
    limits = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 300)))
    return limits[int(np.argmax([mcc(truth, score > t) for t in limits]))]


scores = pd.read_csv(Path(__file__).parents[1] / "data" / "scores.csv")
val, test = scores[scores.part == "val"], scores[scores.part == "test"].reset_index(drop=True)
truth = test.target.to_numpy() == 1

guess = {}
for name, (column, limit) in LIMITS.items():
    if limit is None:
        limit = best_threshold(val.target.to_numpy() == 1, val[column].to_numpy())
    guess[name] = test[column].to_numpy() > limit

groups = list(test.groupby("id_measurement").indices.values())
rng = np.random.default_rng(0)
draws = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(DRAWS)]
drawn = {name: np.array([mcc(truth[d], g[d]) for d in draws]) for name, g in guess.items()}

print(f"Test part: {len(test)} signals from {len(groups)} measurements, {truth.sum()} faulty\n")
for name, g in guess.items():
    low, high = np.percentile(drawn[name], [2.5, 97.5])
    print(f"{name:40s}{mcc(truth, g):6.3f}   {low:6.3f} to {high:.3f}")
print("\nDifference in MCC, on the same draws")
for a, b in [("neural network", "one-number rule"), ("model on numbers", "one-number rule"), ("neural network", "model on numbers")]:
    low, high = np.percentile(drawn[a] - drawn[b], [2.5, 97.5])
    print(f"{a + ' - ' + b:40s}{mcc(truth, guess[a]) - mcc(truth, guess[b]):6.3f}   {low:6.3f} to {high:.3f}")
