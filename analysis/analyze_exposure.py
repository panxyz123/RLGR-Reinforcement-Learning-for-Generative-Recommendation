"""What does GRPO promote, and what does it penalize? CPU only, uses the dumps written by dump_topk.py.

Usage: python analysis/analyze_exposure.py [--run grpo_base]
1. Exposure: share of the top-K slots by item popularity, catalogue coverage and Gini, SFT vs the run (test split).
2. Penalty audit: the top 16 of the SFT model on a sample of training sequences stands in for a GRPO rollout at step 0.
   Rewards and advantages follow the "ranking" reward in MiniOneRec rl.py. Real rollouts sample their beams, so this is
   an approximation. Writes results/figures/exposure_<run>.png.
"""
import argparse
import ast
import collections
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import BINS  # noqa: E402
from analysis.plot_curves import AXIS, BLUE, INK, MUTED, style  # noqa: E402
from rlgr_paths import DUMPS, FIGURES, REPO, output  # noqa: E402

NAMES = [b[0] for b in BINS]


def dump(tag, split):
    files = glob.glob(os.path.join(DUMPS, f"topk_{tag}_{split}_*.npz"))
    assert files, f"run dump_topk.py for {tag} on {split} first"
    return dict(np.load(max(files, key=lambda p: int(p.rsplit("_", 1)[1][:-4]))))


def gini(c):
    c, n = np.sort(c), len(c)
    return 2 * (np.arange(1, n + 1) * c).sum() / (n * c.sum()) - (n + 1) / n


def advantages(items, target):
    """Group-normalized advantages of the "ranking" reward: 1 for a hit, and a rank-weighted penalty for misses."""
    G = items.shape[1]
    w = 1 / np.log2(np.arange(G) + 2)
    hit = items == target[:, None]
    has = hit.any(1)
    r = np.where(hit, 1.0, -w / w.sum()) * has[:, None]
    return hit, has, np.where(has[:, None], (r - r.mean(1, keepdims=True)) / (r.std(1, ddof=1, keepdims=True) + 1e-4), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="grpo_base")
    ap.add_argument("--base", default="sft_full")
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    lists = {a.base: dump(a.base, "test"), a.run: dump(a.run, "test")}
    sids = lists[a.base]["sids"]
    assert (sids == lists[a.run]["sids"]).all()
    N, row = len(sids), {s: i for i, s in enumerate(sids)}
    with open(os.path.join(a.repo, "data", "Amazon", "train", "Office_Products_5_2016-10-2018-11.csv"), newline="") as f:
        train = [(r["user_id"], row[ast.literal_eval(r["history_item_sid"])[-1].strip()], row[r["item_sid"].strip()]) for r in csv.DictReader(f)]
    pop = np.bincount([t for _, _, t in train], minlength=N)
    bucket = np.array([next(i for i, (_, lo, hi, _) in enumerate(BINS) if lo <= p <= hi) for p in pop])
    share = lambda b: [100 * (b == k).mean() for k in range(3)]
    row_fmt = lambda v: "  ".join(f"{n} {x:5.1f}%" for n, x in zip(NAMES, v))
    print("catalogue     ", row_fmt(share(bucket)))
    print("test targets  ", row_fmt(share(bucket[lists[a.base]["target"]])))

    exposure = {}
    for K in (10, 16, 100, 500):
        for tag, z in lists.items():
            items = z["items"][:, :K]
            c = np.bincount(items.ravel(), minlength=N)
            exposure[K, tag] = share(bucket[items])
            print(f"top {K:3d} {tag:10}", row_fmt(exposure[K, tag]), f" coverage {(c > 0).sum()}/{N}  Gini {gini(c):.3f}")

    z = dump(a.base, "train")
    items, target = z["items"][:, :16], z["target"]
    hit, has, adv = advantages(items, target)
    b, live = bucket[items], np.repeat(has[:, None], 16, 1)
    print(f"\npenalty audit: {len(target)} training sequences, {100 * has.mean():.1f}% of groups have a hit")
    net = []
    for k, name in enumerate(NAMES):
        m = live & (b == k)
        net.append(adv[m].sum())
        print(f"{name}: {100 * m.sum() / live.sum():.0f}% of slots, hit rate per slot {100 * hit[m].mean():.1f}%, "
              f"{100 * (m & ~hit).sum() / (live & ~hit).sum():.0f}% of penalties, {100 * (m & hit).sum() / hit.sum():.0f}% of rewards, "
              f"net advantage {net[-1]:+.0f} ({adv[m].mean():+.3f} per slot)")
    after = collections.defaultdict(list)
    for u, last, nxt in train:
        after[last].append((u, nxt))
    rng, seen, rand = np.random.default_rng(0), [], []
    for g in np.where(has)[0]:
        u0, last, _ = train[int(z["row"][g])]
        others = {n for u, n in after[last] if u != u0}
        seen += [i in others for i in items[g][~hit[g]]]
        rand += [i in others for i in rng.choice(N, 15, p=pop / pop.sum())]
    print(f"penalized items that another user bought right after the same last item: {100 * np.mean(seen):.1f}% "
          f"(items drawn by popularity: {100 * np.mean(rand):.1f}%)")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), dpi=150)
    x, width = np.arange(3), 0.36
    for ax, K in zip(axes, (10, 500)):
        for off, tag, color, label in ((-1, a.base, "#b9b9b9", "SFT"), (1, a.run, BLUE, "GRPO")):
            v = exposure[K, tag]
            ax.bar(x + off * (width / 2 + 0.01), v, width, color=color, label=label)
            for xi, vi in zip(x, v):
                ax.text(xi + off * (width / 2 + 0.01), vi + 1, f"{vi:.0f}", ha="center", fontsize=9, color=INK)
        style(ax, f"Who fills the top {K}, test split", "Share of slots (%)")
    axes[0].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")
    axes[2].bar(x, net, 0.5, color=[BLUE if v > 0 else "#f47230" for v in net])
    axes[2].axhline(0, color=AXIS, linewidth=1.2)
    for xi, v in zip(x, net):
        axes[2].annotate(f"{v:+.0f}", (xi, v), xytext=(0, 5 if v > 0 else -13), textcoords="offset points", ha="center", fontsize=9, color=INK)
    style(axes[2], "Net push from the reward at step 0", "Sum of advantages")
    axes[2].margins(y=0.15)
    for ax in axes:
        ax.set_xticks(x, NAMES)
        ax.set_xlabel("Item popularity (training purchases)", fontsize=9, color=MUTED)
    fig.tight_layout(w_pad=2.5)
    path = output(FIGURES, f"exposure_{a.run}.png")
    fig.savefig(path)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
