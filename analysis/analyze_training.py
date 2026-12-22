"""Training-signal diagnostics for a GRPO run. CPU only.

Usage: python analysis/analyze_training.py [--run grpo_base]
1. Gradient clipping: how often the logged gradient norm exceeds max_grad_norm (0.3 in MiniOneRec rl.py).
2. Who gets a learning signal: share of rollout groups with a hit, by popularity of the target (SFT top 16 on training
   sequences stands in for the first rollouts; needs dump_topk.py --split train for the base model).
3. Calibration of the top-1 probability on test (needs dump_logp.py for the base model and the run).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import BINS  # noqa: E402
from analysis.analyze_exposure import dump  # noqa: E402
from rlgr_paths import DUMPS, REPO, RUNS  # noqa: E402

NAMES = [b[0] for b in BINS]


def calibration(path):
    z = np.load(path)
    p = np.exp(z["logp"].astype(np.float64))
    p /= p.sum(1, keepdims=True)
    conf, correct = p.max(1), p.argmax(1) == z["target"]
    edges = np.quantile(conf, np.linspace(0, 1, 11))[1:-1]
    b = np.digitize(conf, edges)
    ece = sum(abs(conf[b == k].mean() - correct[b == k].mean()) * (b == k).mean() for k in range(10))
    return conf.mean(), correct.mean(), ece, conf[b == 9].mean(), correct[b == 9].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="grpo_base")
    ap.add_argument("--base", default="sft_full")
    ap.add_argument("--max_grad_norm", type=float, default=0.3)
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()

    with open(os.path.join(RUNS, f"{a.run}.jsonl")) as f:
        g = np.array([json.loads(x)["grad_norm"] for x in f])
    print(f"gradient norm: median {np.median(g):.2f}, 5th to 95th percentile {np.percentile(g, 5):.2f} to "
          f"{np.percentile(g, 95):.2f}; above {a.max_grad_norm} (clipped) in {100 * (g > a.max_grad_norm).mean():.1f}% of {len(g)} steps")

    z = dump(a.base, "train")
    sids = z["sids"]
    row = {s: i for i, s in enumerate(sids)}
    with open(os.path.join(a.repo, "data", "Amazon", "train", "Office_Products_5_2016-10-2018-11.csv"), newline="") as f:
        pop = np.bincount([row[r["item_sid"].strip()] for r in csv.DictReader(f)], minlength=len(sids))
    bucket = np.array([next(i for i, (_, lo, hi, _) in enumerate(BINS) if lo <= p <= hi) for p in pop])
    has = (z["items"][:, :16] == z["target"][:, None]).any(1)
    tb = bucket[z["target"]]
    print(f"\nlearning signal: {100 * has.mean():.1f}% of {len(has)} groups have a hit")
    for k, name in enumerate(NAMES):
        m = tb == k
        print(f"  target {name:18}: {100 * m.mean():4.1f}% of prompts, {100 * has[m].mean():4.1f}% with a hit, "
              f"{100 * (has & m).sum() / has.sum():4.1f}% of the groups with a hit")

    print("\ntop-1 calibration on test (renormalized over valid SIDs)")
    for tag in (a.base, a.run):
        c, acc, ece, c10, a10 = calibration(os.path.join(DUMPS, f"logp_{tag}_test_1000.npz"))
        print(f"  {tag:12} mean confidence {c:.3f}, accuracy {acc:.3f}, ECE {ece:.3f}; most confident 10%: confidence {c10:.2f}, accuracy {a10:.2f}")


if __name__ == "__main__":
    main()
