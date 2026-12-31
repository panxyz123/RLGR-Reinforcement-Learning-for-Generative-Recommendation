"""Paired comparison of two checkpoints on the same sequences: all targets, and by popularity of the target. CPU only.

Each argument is A:B and prints A minus B in percentage points with a 95% interval clustered by user (users appear in
several sequences). Tags are those of results/eval/ranks_<tag>_<split>_<n>.npz. A1+A2 averages the metrics of several
checkpoints per sequence, e.g. two training seeds; the interval still covers sequences only, not training seeds.

Usage: python analysis/compare_runs.py grpo_base_s1728:sft_full grpo_base_s1728+grpo_base_seed1_s1728:sft_full
"""
import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import BINS, clustered, rows, show  # noqa: E402
from analysis.plot_curves import METRICS, load  # noqa: E402
from rlgr_paths import REPO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+", help="A:B, where each side is a tag or several tags joined by +")
    ap.add_argument("--split", default="test")
    ap.add_argument("--hit1", action="store_true", help="also compare hit@1")
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    metrics = {**({"hit@1": lambda r: (r <= 1).astype(float)} if a.hit1 else {}), **METRICS}

    pop = collections.Counter(s for _, s in rows(a.repo, "train"))
    held = rows(a.repo, a.split)
    user, count = np.array([u for u, _ in held]), np.array([pop[s] for _, s in held])
    groups = [("all", np.ones(len(user), bool))] + [(name, (count >= lo) & (count <= hi)) for name, lo, hi, _ in BINS]
    print(f"{a.split}: {len(user)} sequences from {len(set(user))} users; * = interval excludes 0")
    for pair in a.pairs:
        x, y = pair.split(":")
        value = lambda side, f: np.mean([f(load(t, a.split)[0]) for t in side.split("+")], axis=0)  # noqa: E731
        print(f"\n{x} minus {y}")
        for name, m in groups:
            print(f"  {name:18} n={m.sum():4}  " + "  ".join(
                f"{k} {show(clustered(value(x, f) - value(y, f), user, m))}" for k, f in metrics.items()))


if __name__ == "__main__":
    main()
