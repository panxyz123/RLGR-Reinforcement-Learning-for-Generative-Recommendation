"""Experiment P2-16: does the penalty on misses cause GRPO's recall loss? Design and decision rule fixed on Dec 21, 2026,
before any of the new runs existed.

Penalty   For each training prompt GRPO samples 16 items. If the target is among them, it gets a positive advantage and
          the other 15 a negative one, the penalty. If not, all 16 get 0.
New runs  Penalties set to 0 (MISS=0), everything else as in the standard runs, seeds 42 and 1, stopped at step 346.
D         hit@500 without penalties minus hit@500 of the standard run at the same step, in points, on all test
          sequences, averaged over the two seeds; 95% interval clustered by user. Standard GRPO loses 1.83 at this step.
Check     The new runs must have moved: mean KL to SFT over the 100 steps before the stop is at least half that of the
          standard runs. A model that has not learned cannot lose recall, so otherwise the runs are continued.
Rule      interval above 0 and D >= 0.9 (half the loss)      penalties are the main cause at this step
          interval above 0 and D < 0.9                       penalties are part of the cause
          interval reaches 0, upper end below 0.9            penalties are not the main cause
          interval reaches 0, upper end 0.9 or more          undecided, the runs are continued
All other metrics are printed as secondary results and do not enter the decision.

Usage: python analysis/analyze_no_penalty.py [--repo <MiniOneRec>]
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import BINS, clustered, rows, show  # noqa: E402
from analysis.plot_curves import METRICS, load  # noqa: E402
from rlgr_paths import REPO, RUNS  # noqa: E402

HALF = 0.9


def verdict(d, half_width, kl_ratio):
    if kl_ratio < 0.5:
        return "check failed: the new runs moved too little, continue them"
    if d - half_width > 0:
        return "penalties are the main cause at this step" if d >= HALF else "penalties are part of the cause"
    return "undecided, continue the runs" if d + half_width >= HALF else "penalties are not the main cause"


def drift(run, step):
    with open(os.path.join(RUNS, f"{run}.jsonl")) as f:
        kl = {r["step"]: r["kl_to_sft"] for r in map(json.loads, f)}
    return np.mean([kl[s] for s in range(step - 99, step + 1)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", nargs="+", default=["grpo_miss0", "grpo_miss0_seed1"])
    ap.add_argument("--standard", nargs="+", default=["grpo_base", "grpo_base_seed1"])
    ap.add_argument("--step", type=int, default=346)
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()

    held, pop = rows(a.repo, "test"), collections.Counter(s for _, s in rows(a.repo, "train"))
    user, count = np.array([u for u, _ in held]), np.array([pop[s] for _, s in held])
    value = lambda runs, f: np.mean([f(load(f"{r}_s{a.step}", "test")[0]) for r in runs], axis=0)  # noqa: E731
    f500 = METRICS["hit@500"]
    d, e = clustered(value(a.new, f500) - value(a.standard, f500), user)
    kl_new, kl_std = (np.mean([drift(r, a.step) for r in runs]) for runs in (a.new, a.standard))
    print(f"step {a.step}, {len(user)} test sequences, new {a.new}, standard {a.standard}")
    print(f"check: KL to SFT {kl_new:.1f} without penalties, {kl_std:.1f} standard, ratio {kl_new / kl_std:.2f} (needs 0.5)")
    print(f"D = {d:+.2f} ±{e:.2f}\ndecision: {verdict(d, e, kl_new / kl_std)}")

    print("\nSecondary results")
    base = lambda f: f(load("sft_full", "test")[0])  # noqa: E731
    pairs = [("without penalties vs standard, both seeds", a.new, a.standard)]
    pairs += [(f"{x} vs {y}", [x], [y]) for x, y in zip(a.new, a.standard)]
    pairs += [("without penalties vs SFT, both seeds", a.new, None), ("standard vs SFT, both seeds", a.standard, None)]
    for name, x, y in pairs:
        print(f"  {name}")
        for g, m in [("all", np.ones(len(user), bool))] + [(n, (count >= lo) & (count <= hi)) for n, lo, hi, _ in BINS]:
            print(f"    {g:18}" + "  ".join(
                f"{k} {show(clustered(value(x, f) - (value(y, f) if y else base(f)), user, m))}" for k, f in METRICS.items()))


if __name__ == "__main__":
    main()
