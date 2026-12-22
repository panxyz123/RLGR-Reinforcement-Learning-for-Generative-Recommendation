"""Plot and tabulate a GRPO run against the SFT baseline, from the per-user ranks in results/eval/.

Usage: python analysis/plot_curves.py [--run grpo_base] [--versus other_run]      (CPU only; needs numpy and matplotlib)
--versus also prints run minus other_run at the steps both have, paired by user.
Writes results/figures/curves_<run>.png. Intervals are 95% paired intervals over sequences: they do not cover the
variation between training seeds. analyze_dynamics.py clusters by user, which changes them very little.
"""
import argparse
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlgr_paths import EVAL, FIGURES, output  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def ndcg10(rank):
    return np.where(rank <= 10, 1 / np.log2(rank + 1), 0)


METRICS = {"NDCG@10": ndcg10, **{f"hit@{k}": (lambda r, k=k: (r <= k).astype(float)) for k in (10, 100, 500)}}


def load(tag, split):
    files = glob.glob(os.path.join(EVAL, f"ranks_{tag}_{split}_*.npz"))
    assert files, f"no ranks for {tag} {split}"
    path = max(files, key=lambda p: int(re.search(r"_(\d+)\.npz$", p)[1]))  # the fullest evaluation
    with np.load(path) as z:
        return z["rank"], z["entropy"]


def curves(run, base, split):
    pattern = re.compile(rf"ranks_{re.escape(run)}_s(\d+)_{split}_\d+\.npz$")
    steps = sorted({int(m[1]) for m in map(pattern.search, os.listdir(EVAL)) if m})
    assert steps, f"no checkpoints of {run} on {split}"
    rank0, ent0 = load(base, split)
    need = lambda r: int(np.sort(r)[int((rank0 <= 500).sum()) - 1])  # candidates to match SFT hit@500
    out = {"step": [0] + steps, "entropy": [ent0.mean()], "need": [need(rank0)]}
    out.update({m: [(0.0, 0.0)] for m in METRICS})
    for s in steps:
        rank, ent = load(f"{run}_s{s}", split)
        assert len(rank) == len(rank0), f"step {s}: {len(rank)} users, baseline has {len(rank0)}"
        for m, f in METRICS.items():
            d = 100 * (f(rank) - f(rank0))
            out[m].append((d.mean(), 1.96 * d.std(ddof=1) / len(d) ** 0.5))
        out["entropy"].append(ent.mean())
        out["need"].append(need(rank))
    out["base"] = {m: 100 * f(rank0).mean() for m, f in METRICS.items()}
    return out


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.set_xlabel("GRPO step", fontsize=9, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="grpo_base")
    ap.add_argument("--base", default="sft_full")
    ap.add_argument("--versus")
    a = ap.parse_args()
    data = {split: curves(a.run, a.base, split) for split in ("test", "valid")}

    for split, c in data.items():
        print(f"\n{split}: change vs SFT in points, 95% paired interval; * = interval excludes 0")
        print("SFT   " + "  ".join(f"{m} {v:.2f}" for m, v in c["base"].items()))
        for i, s in enumerate(c["step"][1:], 1):
            cells = [f"{m} {c[m][i][0]:+.2f} ±{c[m][i][1]:.2f}{'*' if abs(c[m][i][0]) > c[m][i][1] else ' '}" for m in METRICS]
            print(f"{s:5d} " + "  ".join(cells) + f"  entropy {c['entropy'][i]:.2f}  match SFT hit@500 at K={c['need'][i]}")

    if a.versus:
        for split, c in data.items():
            common = [s for s in c["step"][1:] if s in curves(a.versus, a.base, split)["step"]]
            print(f"\n{split}: {a.run} minus {a.versus}, points, 95% paired interval")
            for s in common:
                r1, r2 = load(f"{a.run}_s{s}", split)[0], load(f"{a.versus}_s{s}", split)[0]
                cells = []
                for m, f in METRICS.items():
                    d = 100 * (f(r1) - f(r2))
                    e = 1.96 * d.std(ddof=1) / len(d) ** 0.5
                    cells.append(f"{m} {d.mean():+.2f} ±{e:.2f}{'*' if abs(d.mean()) > e else ' '}")
                print(f"{s:5d} " + "  ".join(cells))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), dpi=150)
    tops = []
    for ax, split in zip(axes[0], data):
        c, x = data[split], data[split]["step"]
        for m, color in (("hit@10", BLUE), ("hit@500", ORANGE)):
            y, e = np.array(c[m]).T
            ax.fill_between(x, y - e, y + e, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", label=m)
            tops += [abs(y - e).max(), abs(y + e).max()]
        ax.axhline(0, color=AXIS, linewidth=1.2)
        style(ax, f"Change vs SFT, {split} split", "Percentage points")
        ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="lower left", ncol=2)
    for ax in axes[0]:  # same scale, so the two splits can be compared by eye
        ax.set_ylim(-1.15 * max(tops), 1.15 * max(tops))
    for ax, key, title, ylabel, fmt in (
        (axes[1, 0], "entropy", "Entropy of the item distribution, test split", "Nats", "{:.2f}"),
        (axes[1, 1], "need", "Candidates needed to match SFT hit@500, test split", "Candidates (K)", "{:d}"),
    ):
        c = data["test"]
        ax.plot(c["step"], c[key], color=BLUE, linewidth=2, marker="o", markersize=5, markeredgecolor="white")
        for i in (0, -1):
            ax.annotate(fmt.format(c[key][i]), (c["step"][i], c[key][i]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.margins(y=0.2)
        style(ax, title, ylabel)
    fig.text(0.01, 0.005, "Shaded: 95% paired interval, one training seed.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1), h_pad=2.5, w_pad=2.5)
    path = output(FIGURES, f"curves_{a.run}.png")
    fig.savefig(path)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
