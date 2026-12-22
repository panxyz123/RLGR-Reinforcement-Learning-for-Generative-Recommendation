"""Where do the gains and losses of a GRPO run come from? CPU only, uses the per-sequence ranks in results/eval/.

Usage: python analysis/analyze_dynamics.py [--run grpo_base]
1. Change vs SFT by popularity of the target item (its count as a next item in the training split).
2. Training reward signal vs held-out accuracy.
Test only by default (--splits), because validation partly leaks into the RL reward. Intervals are 95% and clustered by user, because users appear in several sequences; they do
not cover the variation between training seeds. Writes results/figures/dynamics_<run>.png.
"""
import argparse
import collections
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.plot_curves import AXIS, BLUE, INK, METRICS, MUTED, ORANGE, curves, load, style  # noqa: E402
from rlgr_paths import FIGURES, REPO, RUNS, output  # noqa: E402

AQUA, YELLOW = "#00b894", "#f2a600"
BINS = [("Rare (0 to 5)", 0, 5, AQUA), ("Mid (6 to 60)", 6, 60, ORANGE), ("Popular (over 60)", 61, 10**9, BLUE)]


def rows(repo, split):
    path = os.path.join(repo, "data", "Amazon", split, "Office_Products_5_2016-10-2018-11.csv")
    with open(path, newline="") as f:
        return [(r["user_id"], r["item_sid"].strip()) for r in csv.DictReader(f)]


def clustered(d, user, denom=None):
    """Mean of d in points and its 95% half-width, clustered by user. denom restricts to a subgroup (0/1 mask)."""
    w = np.ones(len(d)) if denom is None else denom.astype(float)
    mean = (d * w).sum() / w.sum()
    _, idx = np.unique(user, return_inverse=True)
    g = np.bincount(idx, weights=(d - mean) * w)
    return 100 * mean, 196 * np.sqrt((g**2).sum() * len(g) / (len(g) - 1)) / w.sum()


def show(v):
    return f"{v[0]:+6.2f} ±{v[1]:.2f}{'*' if abs(v[0]) > v[1] else ' '}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="grpo_base")
    ap.add_argument("--base", default="sft_full")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--splits", default="test", help="held-out splits to pool; validation partly leaks into the RL reward")
    a = ap.parse_args()

    pop = collections.Counter(s for _, s in rows(a.repo, "train"))
    held = {sp: rows(a.repo, sp) for sp in a.splits.split(",")}
    steps = curves(a.run, a.base, "test")["step"][1:]
    pool = lambda tag: np.concatenate([load(tag, sp)[0] for sp in held])
    user = np.array([u for sp in held for u, _ in held[sp]])
    split = np.array([sp for sp in held for _ in held[sp]])
    count = np.array([pop[s] for sp in held for _, s in held[sp]])
    base = pool(a.base)
    ranks = {s: pool(f"{a.run}_s{s}") for s in steps}
    assert len(base) == len(user)
    last = steps[-1]

    print(f"{len(user)} sequences from {len(set(user))} users; * = 95% interval clustered by user excludes 0")
    for name, m in [("pooled", np.ones(len(user), bool))] + [(sp, split == sp) for sp in held]:
        cells = [f"{k} {show(clustered(f(ranks[last]) - f(base), user, m))}" for k, f in METRICS.items()]
        print(f"all items, {name:6} step {last}: " + "  ".join(cells))

    print("\nBy popularity of the target item")
    for name, lo, hi, _ in BINS:
        m = (count >= lo) & (count <= hi)
        print(f"{name}: {100 * m.mean():.0f}% of sequences; SFT " + "  ".join(f"{k} {100 * f(base)[m].mean():.1f}" for k, f in METRICS.items()))
        for s in (steps[1], steps[len(steps) // 2], last):
            print(f"  step {s:5d}  " + "  ".join(f"{k} {show(clustered(f(ranks[s]) - f(base), user, m))}" for k, f in METRICS.items()))
        for sp in held:
            mm = m & (split == sp)
            print(f"  {sp:5} end  " + "  ".join(f"{k} {show(clustered(f(ranks[last]) - f(base), user, mm))}" for k, f in METRICS.items()))
    total = (METRICS["NDCG@10"](ranks[last]) - METRICS["NDCG@10"](base)).sum()
    for name, lo, hi, _ in BINS:
        m = (count >= lo) & (count <= hi)
        part = (METRICS["NDCG@10"](ranks[last]) - METRICS["NDCG@10"](base))[m].sum()
        print(f"share of the total NDCG@10 gain from {name}: {100 * part / total:.0f}%")

    with open(os.path.join(RUNS, f"{a.run}.jsonl")) as f:
        log = [json.loads(x) for x in f]
    edges = [0] + steps
    hit = 100 * (1 - np.array([r["frac_groups_zero_variance"] for r in log]))
    at = np.array([r["step"] for r in log])
    train = [hit[(at > lo) & (at <= hi)].mean() for lo, hi in zip(edges, edges[1:])]
    held16 = [100 * (r <= 16).mean() for r in [base] + [ranks[s] for s in steps]]
    print("\nshare of training groups with a hit, per interval:", " ".join(f"{x:.1f}" for x in train))
    print("held-out hit@16 at step 0 and each checkpoint:   ", " ".join(f"{x:.1f}" for x in held16))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
    for ax, key in ((axes[0], "NDCG@10"), (axes[1], "hit@500")):
        for name, lo, hi, color in BINS:
            m = (count >= lo) & (count <= hi)
            f = METRICS[key]
            y, e = np.array([(0.0, 0.0)] + [clustered(f(ranks[s]) - f(base), user, m) for s in steps]).T
            ax.fill_between(edges, y - e, y + e, color=color, alpha=0.13, linewidth=0)
            ax.plot(edges, y, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", label=name)
        ax.axhline(0, color=AXIS, linewidth=1.2)
        style(ax, f"{key}: change vs SFT by item popularity", "Percentage points")
        ax.margins(y=0.12)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left", title="Training purchases", title_fontsize=9)
    mid = [(lo + hi) / 2 for lo, hi in zip(edges, edges[1:])]
    ax = axes[2]
    ax.plot(mid, np.array(train) - train[0], color=ORANGE, linewidth=2, marker="o", markersize=5, markeredgecolor="white", label="Training groups with a hit (from first interval)")
    ax.plot(edges, np.array(held16) - held16[0], color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor="white", label="Held-out hit@16 (from SFT)")
    ax.axhline(0, color=AXIS, linewidth=1.2)
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")
    style(ax, "Reward signal vs held-out accuracy", "Percentage points")
    ax.margins(y=0.25)
    fig.text(0.008, 0.01, "Valid and test pooled, one training seed. Shaded: 95% interval clustered by user.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=2.5)
    path = output(FIGURES, f"dynamics_{a.run}.png")
    fig.savefig(path)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
