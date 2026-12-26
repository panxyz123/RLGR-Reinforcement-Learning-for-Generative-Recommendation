"""Generative models against the two-stage traditional recommender of baselines/run_traditional.py, on test. CPU only.

Main comparison, fixed on Dec 25, 2026 before any result existed: the anchor model (mean of two seeds) against the two-stage
pipeline (mean of two seeds). A metric counts as matched when the generative model is not significantly lower (95% interval
clustered by user) and at most 1 point (hit@500) or 0.3 points (NDCG@10) lower.

Shared quota: 500 slots given to the traditional retrieval alone, or 250 to it and 250 to a generative model. Slots freed by
duplicates are not refilled, so the shared numbers are lower bounds.

Usage: python analysis/compare_traditional.py [--repo <MiniOneRec>]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import clustered, rows, show  # noqa: E402
from analysis.plot_curves import METRICS, load  # noqa: E402
from rlgr_paths import REPO  # noqa: E402

GENERATIVE = {
    "SFT": ["sft_full"],
    "GRPO": ["grpo_base_s1728", "grpo_base_seed1_s1728"],
    "GRPO + anchor": ["grpo_anchor_s1728", "grpo_anchor_seed1_s1728"],
}
TRADITIONAL = {
    "Two-stage": ["trad_two_stage", "trad_two_stage_seed1"],
    "Retrieval only (fused)": ["trad_recall", "trad_recall_seed1"],
    "SASRec, single model": ["sasrec", "sasrec_seed1"],
    "Channel: item CF": ["trad_channel_item_cf"],
    "Channel: SASRec": ["trad_channel_sasrec", "trad_channel_sasrec_seed1"],
    "Channel: text": ["trad_channel_content"],
    "Channel: popularity": ["trad_channel_popular"],
}
MARGIN = {"hit@500": 1.0, "NDCG@10": 0.3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    held = rows(a.repo, "test")
    user = np.array([u for u, _ in held])
    known = np.isin(user, list({u for u, _ in rows(a.repo, "train")}))
    everyone = np.ones(len(user), bool)
    ranks = {n: [load(t, "test")[0] for t in tags] for n, tags in {**GENERATIVE, **TRADITIONAL}.items()}
    assert all(len(r) == len(user) for rs in ranks.values() for r in rs)
    value = lambda n, f: np.mean([f(r) for r in ranks[n]], axis=0)  # noqa: E731

    print(f"test, {len(user)} sequences from {len(set(user))} users; several seeds are averaged per sequence")
    for n in ranks:
        print(f"  {n:24}" + "  ".join(f"{k} {100 * value(n, f).mean():5.2f}" for k, f in METRICS.items()))

    print("\nMain comparison: GRPO + anchor minus Two-stage")
    for k, margin in MARGIN.items():
        d, e = clustered(value("GRPO + anchor", METRICS[k]) - value("Two-stage", METRICS[k]), user)
        print(f"  {k}: {d:+.2f} ±{e:.2f}, margin {margin}: {'matched' if d + e >= 0 and d >= -margin else 'not matched'}")

    print("\nGenerative minus traditional")
    for g in GENERATIVE:
        for t in ("Two-stage", "SASRec, single model"):
            for name, m in (("all", everyone), ("users seen in training", known), ("new users", ~known)):
                print(f"  {g} - {t}, {name} (n={m.sum()}): " + "  ".join(
                    f"{k} {show(clustered(value(g, f) - value(t, f), user, m))}" for k, f in METRICS.items()))

    print("\nShared quota of 500, hit rate")
    trad = ranks["Retrieval only (fused)"]
    alone = np.mean([r <= 500 for r in trad], axis=0)
    print(f"  traditional 500: {100 * alone.mean():.2f}")
    for g in GENERATIVE:
        pairs = [(t, x) for t, x in zip(trad, ranks[g] * (len(trad) // len(ranks[g])))]
        both = np.mean([(t <= 250) | (x <= 250) for t, x in pairs], axis=0)
        only = np.mean([(x <= 250) & (t > 500) for t, x in pairs])
        print(f"  traditional 250 + {g} 250: {100 * both.mean():.2f}, against traditional 500 {show(clustered(both - alone, user))}, "
              f"against {g} 500 {show(clustered(both - value(g, METRICS['hit@500']), user))}; "
              f"targets in the generative 250 that traditional 500 misses: {100 * only:.2f}%")


if __name__ == "__main__":
    main()
