"""Where does GRPO move probability mass? CPU only, uses the distributions written by dump_logp.py.

Usage: python analysis/analyze_mass.py [--runs grpo_base grpo_miss05]
Probabilities are renormalized over valid SIDs. Intervals are 95% over sequences, one training seed.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import BINS  # noqa: E402
from rlgr_paths import DUMPS, REPO  # noqa: E402

NAMES = [b[0] for b in BINS]


def ci(x):
    return f"{x.mean():+.4f} ±{1.96 * x.std(ddof=1) / len(x) ** 0.5:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="sft_full")
    ap.add_argument("--runs", nargs="+", default=["grpo_base", "grpo_miss05"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    z = {t: np.load(os.path.join(DUMPS, f"logp_{t}_test_{a.n}.npz")) for t in [a.base] + a.runs}
    sids, target = z[a.base]["sids"], z[a.base]["target"].astype(int)
    row = {s: i for i, s in enumerate(sids)}
    with open(os.path.join(a.repo, "data", "Amazon", "train", "Office_Products_5_2016-10-2018-11.csv"), newline="") as f:
        pop = np.bincount([row[r["item_sid"].strip()] for r in csv.DictReader(f)], minlength=len(sids))
    bucket = np.array([next(i for i, (_, lo, hi, _) in enumerate(BINS) if lo <= p <= hi) for p in pop])
    p = {}
    for t, d in z.items():
        e = np.exp(d["logp"].astype(np.float64))
        print(f"{t}: valid SID mass {e.sum(1).mean():.3f}")
        p[t] = e / e.sum(1, keepdims=True)
    q0 = p[a.base]
    mass = lambda q, k: q[:, bucket == k].sum(1)

    print("\nShare of probability mass by item popularity")
    for t, q in p.items():
        print(f"  {t:12}" + "  ".join(f"{NAMES[k]} {mass(q, k).mean():.3f}" for k in range(3)))
    for t in a.runs:
        print(f"  shift {t:6}" + "  ".join(f"{NAMES[k]} {ci(mass(p[t], k) - mass(q0, k))}" for k in range(3)))

    print("\nBy popularity of the target item: change in log p(target), and mass moving to popular items")
    for k in range(3):
        m = bucket[target] == k
        for t in a.runs:
            dl = np.log(p[t][m, target[m]]) - np.log(q0[m, target[m]])
            print(f"  {NAMES[k]:18} n={m.sum():4d} {t:12} dlog p(target) {ci(dl)}  popular mass {ci(mass(p[t][m], 2) - mass(q0[m], 2))}")

    print("\nKL to SFT over the item distribution, and how many items move by more than 10x per sequence")
    for t in a.runs:
        q = p[t]
        kl = q * np.log(q / q0)
        ratio = np.log(q / q0)
        down = ratio < -np.log(10)
        print(f"  {t}: KL {kl.sum(1).mean():.3f} (popular {kl[:, bucket == 2].sum(1).mean():.3f}, mid {kl[:, bucket == 1].sum(1).mean():.3f}, "
              f"rare {kl[:, bucket == 0].sum(1).mean():.3f}); down >10x {down.sum(1).mean():.0f} items, up >10x {(ratio > np.log(10)).sum(1).mean():.0f}; "
              f"mass in own top 10 {np.sort(q, 1)[:, -10:].sum(1).mean():.3f} (SFT {np.sort(q0, 1)[:, -10:].sum(1).mean():.3f})")


if __name__ == "__main__":
    main()
