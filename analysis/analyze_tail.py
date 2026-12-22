"""Why does hit@500 fall after GRPO? Who fills the top 500, and which SID level reorders it. CPU only.

1. Slots: items of each popularity group in the top 10 and top 500 per query, and targets lost or gained at 500
   (needs dump_topk.py on test for the base model and each run).
2. SID levels: log p(item) = log p(a) + log p(b | a) + log p(c | a, b), renormalized over the catalogue. Takes one level
   from GRPO and the other two from SFT, and measures the top 500 of that mixture
   (needs dump_logp.py on test for the base model and each run; skipped for runs without it).

Usage: python analysis/analyze_tail.py [--runs grpo_base grpo_base_seed1] [--repo <MiniOneRec>]
"""
import argparse
import collections
import csv
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlgr_paths import DUMPS, REPO  # noqa: E402

NAME = "Office_Products_5_2016-10-2018-11"
GROUPS = ("rare", "mid", "popular")  # target counted as a next item in training: 0 to 5, 6 to 60, over 60


def groups(repo, sids):
    with open(os.path.join(repo, "data", "Amazon", "train", NAME + ".csv"), newline="") as f:
        n = collections.Counter(r["item_sid"].strip() for r in csv.DictReader(f))
    c = np.array([n[s] for s in sids])
    return np.where(c <= 5, 0, np.where(c <= 60, 1, 2))


def topk(results, tag):
    z = np.load(os.path.join(results, f"topk_{tag}_test_4866.npz"))
    o = np.argsort(z["row"])
    return z["items"][o], z["target"][o], z["sids"]


def member(items, n_sid):
    m = np.zeros((len(items), n_sid), bool)
    np.put_along_axis(m, items.astype(np.int64), True, 1)
    return m


def slots(m, g):
    return [m[:, g == k].sum(1).mean() for k in range(3)]


def fmt(x, p=1):
    return " / ".join(f"{v:.{p}f}" for v in x)


def lse(x, idx, n):
    """log sum exp of the columns of x within each of n groups."""
    m = np.full((len(x), n), -np.inf)
    np.maximum.at(m.T, idx, x.T)
    s = np.zeros((len(x), n))
    np.add.at(s.T, idx, np.exp(x - m[:, idx]).T)
    return m + np.log(s)


def levels(results, tag):
    z = np.load(glob.glob(os.path.join(results, f"logp_{tag}_test_1000.npz"))[0])
    x = z["logp"].astype(np.float64)
    codes = [re.findall(r"<[a-z]_\d+>", s) for s in z["sids"]]
    ia = np.unique([c[0] for c in codes], return_inverse=True)[1]
    ib = np.unique([c[0] + c[1] for c in codes], return_inverse=True)[1]
    A, B = lse(x, ia, ia.max() + 1)[:, ia], lse(x, ib, ib.max() + 1)[:, ib]
    total = lse(x, np.zeros(x.shape[1], int), 1)
    return [A - total, B - A, x - B], z["target"], z["sids"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="sft_full")
    ap.add_argument("--runs", nargs="+", default=["grpo_base", "grpo_base_seed1"])
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--dumps", default=DUMPS)
    a = ap.parse_args()

    S, T, sids = topk(a.dumps, a.base)
    g = groups(a.repo, sids)
    ms, r = member(S, len(sids)), np.arange(len(S))
    print(f"catalogue rare/mid/popular: {np.bincount(g, minlength=3)}")
    print(f"{a.base}: top 10 {fmt(slots(member(S[:, :10], len(sids)), g), 2)}, top 500 {fmt(slots(ms, g))}")
    for run in a.runs:
        G, t, s = topk(a.dumps, run)
        assert (t == T).all() and (s == sids).all()
        mg = member(G, len(sids))
        print(f"\n{run}: top 10 {fmt(slots(member(G[:, :10], len(sids)), g), 2)}, top 500 {fmt(slots(mg, g))}")
        print(f"  entered top 500 {fmt(slots(mg & ~ms, g))}, left {fmt(slots(ms & ~mg, g))}")
        for k, name in enumerate(GROUPS):
            m = g[T] == k
            i, o = ms[r, T][m], mg[r, T][m]
            print(f"  {name:8} targets: lost {(i & ~o).sum()}, gained {(~i & o).sum()}, hit@500 {100 * (o.mean() - i.mean()):+.2f}")
        if not os.path.exists(os.path.join(a.dumps, f"logp_{run}_test_1000.npz")):
            continue
        ls, lt, lsid = levels(a.dumps, a.base)
        lg, lt2, _ = levels(a.dumps, run)
        assert (lt == lt2).all() and (lsid == sids).all()

        def measure(parts):
            x = sum(parts)
            top = np.argpartition(-x, 499, axis=1)[:, :500]
            m = member(top, len(sids))
            hit = m[np.arange(len(x)), lt]
            return np.array(slots(m, g)), np.array([100 * hit[g[lt] == k].mean() for k in range(3)])

        s0, h0 = measure(ls)
        print("  first 1,000 test rows, change vs SFT when GRPO supplies only the named SID levels: slots | hit@500")
        for name, use in (("a", (1, 0, 0)), ("b|a", (0, 1, 0)), ("c|ab", (0, 0, 1)), ("a, b|a", (1, 1, 0)), ("all", (1, 1, 1))):
            s1, h1 = measure([lg[k] if use[k] else ls[k] for k in range(3)])
            print(f"    {name:7} {fmt(s1 - s0)} | {fmt(h1 - h0)}")


if __name__ == "__main__":
    main()
