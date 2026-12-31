"""All methods on one plot: change in NDCG@10 against change in hit@500, both relative to the SFT model (P3-09). CPU only.

Test split, end of training, percentage points with 95% intervals clustered by user. Methods with two training seeds are
averaged per sequence. Intervals cover test sequences, not training seeds.

Usage: python analysis/plot_tradeoff.py   (prints the table, writes results/figures/tradeoff.png)
"""
import csv
import os
import sys

import matplotlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.analyze_dynamics import clustered  # noqa: E402
from analysis.plot_curves import METRICS, load  # noqa: E402
from rlgr_paths import FIGURES, REPO, output  # noqa: E402

# name, checkpoints, corrected reward labels, label offset in points
METHODS = [
    ("GRPO", ["grpo_base_s1728", "grpo_base_seed1_s1728"], False, (8, 8)),
    ("GRPO", ["grpo_own_seed1_s1728"], True, (-8, -14)),
    ("GRPO, no penalty", ["grpo_miss0_seed1_s1728"], False, (8, 6)),
    ("GRPO + anchor", ["grpo_anchor_s1728", "grpo_anchor_seed1_s1728"], False, (8, 6)),
    ("GRPO + judge", ["grpo_judge_seed1_s1728"], True, (8, -14)),
    ("S-DPO, own rollouts as negatives", ["sdpo_beam_seed1_s1728"], True, (-8, 8)),
    ("S-DPO, random negatives", ["sdpo_seed42_s1728", "sdpo_seed1_s1728"], True, (-8, -14)),
]
INK, SOFT, GRPO, SDPO = "#191919", "#666666", "#257de0", "#f47230"


def main():
    path = os.path.join(REPO, "data", "Amazon", "test", "Office_Products_5_2016-10-2018-11.csv")
    with open(path, newline="") as f:
        user = np.array([r["user_id"] for r in csv.DictReader(f)])
    base = load("sft_full", "test")[0]
    print(f"test, {len(user)} sequences, end of training minus SFT; * = interval excludes 0\n")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
    ax.axhline(0, color="#c8c8c8", lw=1, zorder=0)
    ax.axvline(0, color="#c8c8c8", lw=1, zorder=0)
    ax.plot(0, 0, "o", ms=8, color=INK)
    ax.annotate("SFT", (0, 0), (8, -14), textcoords="offset points", color=INK, fontsize=9)
    for name, tags, fixed, shift in METHODS:
        d = {k: clustered(np.mean([f(load(t, "test")[0]) for t in tags], axis=0) - f(base), user) for k, f in METRICS.items()}
        seeds = f"{len(tags)} seed" + "s" * (len(tags) > 1)
        print(f"{name:34}{'corrected' if fixed else 'upstream':>10} labels, {seeds:8}" + "  ".join(
            f"{k} {m:+.2f} ±{e:.2f}{'*' if abs(m) > e else ' '}" for k, (m, e) in d.items()))
        (x, ex), (y, ey) = d["hit@500"], d["NDCG@10"]
        color = SDPO if name.startswith("S-DPO") else GRPO
        ax.errorbar(x, y, xerr=ex, yerr=ey, color=color, lw=1, alpha=0.35, zorder=1)
        ax.plot(x, y, "o", ms=9, mec=color, mew=2, mfc=color if fixed else "white", zorder=2)
        ax.annotate(f"{name} ({seeds})", (x, y), shift, textcoords="offset points", color=INK, fontsize=9, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.8), ha="left" if shift[0] > 0 else "right", zorder=3)
    for color, fill, text in ((GRPO, GRPO, "GRPO"), (SDPO, SDPO, "S-DPO"), (SOFT, SOFT, "corrected reward labels"), (SOFT, "white", "upstream reward labels")):
        ax.plot([], [], "o", ms=8, mec=color, mew=2, mfc=fill, label=text)
    ax.legend(frameon=False, fontsize=8, loc="lower left", labelcolor=SOFT)
    ax.set_xlabel("Recall: change in hit@500 (points)", color=SOFT)
    ax.set_ylabel("Head: change in NDCG@10 (points)", color=SOFT)
    ax.set_title("Head and recall after post-training, relative to SFT", loc="left", color=INK, fontsize=12)
    ax.set_xlim(-7.5, 5)
    ax.tick_params(colors=SOFT, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(output(FIGURES, "tradeoff.png"))


if __name__ == "__main__":
    main()
