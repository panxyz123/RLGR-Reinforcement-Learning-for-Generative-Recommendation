"""Candidate merging (P3-02): the GRPO model fills the first k slots, the SFT model fills the rest. CPU only.

A no-training way to keep GRPO's head ranking and SFT's recall, like merging two retrieval channels. Uses the top-500
lists from dump_topk.py on test. The cost is running both models online.

Usage: python analysis/candidate_merge.py [--runs grpo_base grpo_base_seed1] [--heads 10 20 50 100] [--repo <MiniOneRec>]
With --repo, intervals are clustered by user and results are also split by target popularity; without it, intervals
treat sequences as independent (slightly narrower).
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlgr_paths import DUMPS, EVAL, output  # noqa: E402

NAME = "Office_Products_5_2016-10-2018-11"
GROUPS = [("rare", 0, 5), ("mid", 6, 60), ("popular", 61, 10**9)]


def load(tag):
    z = np.load(os.path.join(DUMPS, f"topk_{tag}_test_4866.npz"))
    order = np.argsort(z["row"])
    return z["items"][order], z["target"][order], z["sids"]


def merge(head, tail, k):
    """First k of head, then tail without duplicates, cut to the list length."""
    out = np.empty_like(head)
    for i in range(len(head)):
        top = head[i, :k]
        rest = tail[i][~np.isin(tail[i], top)]
        out[i] = np.concatenate([top, rest])[: head.shape[1]]
    return out


def rank_of(items, target):
    """1-based rank of the target in each list, 10**9 if absent."""
    hit = items == target[:, None]
    return np.where(hit.any(1), hit.argmax(1) + 1, 10**9)


METRICS = {
    "NDCG@10": lambda r: np.where(r <= 10, 1 / np.log2(r + 1), 0.0) * 100,
    "hit@10": lambda r: (r <= 10) * 100.0,
    "hit@100": lambda r: (r <= 100) * 100.0,
    "hit@500": lambda r: (r <= 500) * 100.0,
}


def interval(d, cluster):
    """Mean and 95% half-width; clusters are summed first when given."""
    if cluster is not None:
        _, inv = np.unique(cluster, return_inverse=True)
        s, n = np.bincount(inv, d), np.bincount(inv)
        m = s.sum() / n.sum()
        return m, 1.96 * np.sqrt(len(n) / (len(n) - 1) * ((s - m * n) ** 2).sum()) / n.sum()
    return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="sft_full")
    ap.add_argument("--runs", nargs="+", default=["grpo_base", "grpo_base_seed1"])
    ap.add_argument("--heads", type=int, nargs="+", default=[10, 20, 50, 100])
    ap.add_argument("--repo", default=None, help="MiniOneRec checkout, for user clustering and popularity groups")
    a = ap.parse_args()

    sft, target, sids = load(a.base)
    user, group = None, None
    if a.repo:
        data = os.path.join(a.repo, "data", "Amazon")
        with open(os.path.join(data, "test", NAME + ".csv"), newline="") as f:
            test = list(csv.DictReader(f))
        with open(os.path.join(data, "train", NAME + ".csv"), newline="") as f:
            pop = Counter(r["item_sid"].strip() for r in csv.DictReader(f))
        assert [sids[t] for t in target] == [r["item_sid"].strip() for r in test], "test order mismatch"
        user = np.array([r["user_id"] for r in test])
        c = np.array([pop[r["item_sid"].strip()] for r in test])
        group = {g: (c >= lo) & (c <= hi) for g, lo, hi in GROUPS}

    r_sft = rank_of(sft, target)
    rows = []
    print("test, change vs SFT in points (95% interval); merged = GRPO for the first k slots, then SFT")
    for run in a.runs:
        grpo, t2, _ = load(run)
        assert (t2 == target).all()
        for name, items in [(run, grpo)] + [(f"{run} + SFT, k={k}", merge(grpo, sft, k)) for k in a.heads]:
            r = rank_of(items, target)
            row = {"method": name}
            for m, f in METRICS.items():
                mean, hw = interval(f(r) - f(r_sft), user)
                row[m] = round(float(mean), 2)
                row[m + "_ci"] = round(float(hw), 2)
            if group:
                for g, mask in group.items():
                    d = METRICS["hit@500"](r[mask]) - METRICS["hit@500"](r_sft[mask])
                    row[f"hit@500_{g}"] = round(float(interval(d, user[mask])[0]), 2)
            rows.append(row)
            print(f"  {name:28} " + "  ".join(f"{m} {row[m]:+.2f} ±{row[m + '_ci']:.2f}" for m in METRICS)
                  + ("  | hit@500 rare/mid/popular " + " ".join(f"{row[f'hit@500_{g}']:+.2f}" for g, *_ in GROUPS) if group else ""))
    with open(output(EVAL, "candidate_merge.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
