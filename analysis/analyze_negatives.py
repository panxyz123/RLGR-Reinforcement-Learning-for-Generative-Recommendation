"""Why do negatives that resemble the target cost recall, and where should partial credit start? CPU only, no training.

Definitions and rules fixed on Dec 29, 2026, before the results existed.

Data: 2,000 random next-item training rows with the top 16 items of the SFT model, a stand-in for the rollouts (real ones are
sampled and drift during training). Beam negatives are the first 15 items that are not the target, as in train/sdpo.py.

1. Does pressure on an item in some prompts hurt it as the target of others?
   pressure   how often an item is a beam negative in the 2,000 rows
   drop       log2 of the target's rank after training minus log2 of its rank under SFT, on test rows; positive is worse
   Test rows are split at the median pressure of their target inside each popularity group, so that popular items are not
   simply compared with rare ones. The effect is drop(high pressure) minus drop(low pressure), averaged over the groups by size.
   Rule: the explanation is supported if the effect of S-DPO with beam negatives is above 0 and also larger than that of
   S-DPO with random negatives (the control, where pressure is the same for every item). Intervals resample target items.
2. Are negatives other people's answers? Share of negatives that follow the same last purchase in another training row, for beam
   negatives and for random ones (exact expectation over the catalogue). Descriptive.
3. Partial credit: a candidate is near the target if the cosine of their title and description embeddings reaches a threshold.
   For each threshold: groups that carry a signal, credited candidates, and how often credited and other candidates follow the
   same last purchase in another training row, as a check from behaviour that near items are related. Descriptive; the
   threshold is chosen afterwards, from training data only.

Usage: python analysis/analyze_negatives.py [--repo <MiniOneRec>]
"""
import argparse
import ast
import collections
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import BINS  # noqa: E402
from analysis.plot_curves import load  # noqa: E402
from rlgr_paths import DUMPS, REPO  # noqa: E402

NAME = "Office_Products_5_2016-10-2018-11"
RUNS = {"S-DPO, beam negatives": "sdpo_beam_seed1_s1728", "S-DPO, random negatives (control)": "sdpo_seed1_s1728",
        "GRPO, corrected labels": "grpo_own_seed1_s1728"}


def effect(drop, high, group, weight):
    return sum(w * (drop[high & (group == g)].mean() - drop[~high & (group == g)].mean()) for g, w in weight.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    base = os.path.join(a.repo, "data", "Amazon")

    def rows(split):
        with open(os.path.join(base, split, NAME + ".csv"), newline="") as f:
            return list(csv.DictReader(f))

    z = np.load(os.path.join(DUMPS, "topk_sft_full_train_2000.npz"))
    sid, n_sids = {s: i for i, s in enumerate(z["sids"])}, len(z["sids"])
    train, test = rows("train"), rows("test")
    target_of = lambda r: sid[r["item_sid"].strip()]  # noqa: E731
    count = np.bincount([target_of(r) for r in train], minlength=n_sids)
    items, target = z["items"][:, :16].astype(int), z["target"].astype(int)
    negatives = np.array([[i for i in x if i != t][:15] for x, t in zip(items, target)])
    hit = (items == target[:, None]).any(1)
    print(f"{len(items)} training rows; the target is among the 16 candidates in {100 * hit.mean():.1f}%")

    print("\n1. Pressure and rank drop (log2 of the rank, positive is worse; 1.0 means the rank doubles)")
    pressure = np.bincount(negatives.ravel(), minlength=n_sids)
    grpo_pressure = np.bincount(negatives[hit].ravel(), minlength=n_sids)  # GRPO penalizes only in groups with a hit
    top = np.sort(pressure)[::-1]
    print(f"  the 10% most pressed items take {100 * top[: n_sids // 10].sum() / top.sum():.0f}% of the beam negatives; "
          f"{100 * (pressure == 0).mean():.0f}% of the catalogue is never one. Random negatives press all items alike")
    t = np.array([target_of(r) for r in test])
    group = np.array([next(g for g, (_, lo, hi, _) in enumerate(BINS) if lo <= count[i] <= hi) for i in t])
    weight = {g: (group == g).mean() for g in range(len(BINS))}
    sft = np.log2(load("sft_full", "test")[0])
    draws = np.random.default_rng(0)
    of_item = collections.defaultdict(list)
    for r, i in enumerate(t):
        of_item[i].append(r)
    of_item = [np.array(v) for v in of_item.values()]
    samples = [np.concatenate([of_item[j] for j in draws.integers(len(of_item), size=len(of_item))]) for _ in range(2000)]
    kept = {}
    for name, tag in RUNS.items():
        p = (grpo_pressure if name.startswith("GRPO") else pressure)[t]
        cut = np.array([np.median(p[group == g]) for g in range(len(BINS))])[group]
        high, drop = p > cut, np.log2(load(tag, "test")[0]) - sft
        value = effect(drop, high, group, weight)
        boot = np.array([effect(drop[s], high[s], group[s], weight) for s in samples])
        kept[name] = value, boot
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"\n  {name}: effect {value:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        for g, (label, *_) in enumerate(BINS):
            m = group == g
            print(f"    {label:18} high pressure n={(m & high).sum():4} drop {drop[m & high].mean():+.3f}   "
                  f"low pressure n={(m & ~high).sum():4} drop {drop[m & ~high].mean():+.3f}")
    (v, b), (vc, bc) = kept["S-DPO, beam negatives"], kept["S-DPO, random negatives (control)"]
    d = np.percentile(b - bc, [2.5, 97.5])
    print(f"\n  beam minus control: {v - vc:+.3f} [{d[0]:+.3f}, {d[1]:+.3f}]")
    print(f"  rule: {'supported' if np.percentile(b, 2.5) > 0 and d[0] > 0 else 'not supported'}")

    print("\n2. Negatives that follow the same last purchase in another training row")
    after = collections.defaultdict(collections.Counter)
    last = [ast.literal_eval(r["history_item_sid"])[-1].strip() for r in train]
    for l, r in zip(last, train):
        after[l][target_of(r)] += 1
    related = np.zeros((len(items), n_sids), bool)
    for k, (row, x) in enumerate(zip(z["row"], target)):
        assert target_of(train[row]) == x
        c = after[last[row]].copy()
        c[x] -= 1
        related[k, [i for i, n in c.items() if n > 0]] = True
    related[np.arange(len(items)), target] = False  # the target is never a negative
    beam, rand = np.take_along_axis(related, negatives, 1).mean(), (related.sum(1) / (n_sids - 1)).mean()
    print(f"  beam negatives {100 * beam:.1f}%, random negatives {100 * rand:.2f}%, ratio {beam / rand:.0f}")

    print("\n3. Partial credit by text similarity")
    emb = np.load(os.path.join(base, "index", "Office_Products.emb-qwen-td.npy")).astype(np.float32)
    with open(os.path.join(base, "info", NAME + ".txt")) as f:
        info = [line.rstrip("\n").split("\t") for line in f]
    assert [int(x[-1]) for x in info] == list(range(len(emb)))
    e = np.zeros((n_sids, emb.shape[1]), np.float32)
    title = {}
    for x, v in zip(info, emb / np.linalg.norm(emb, axis=1, keepdims=True)):  # items that share a SID are averaged
        e[sid[x[0].strip()]] += v
        title.setdefault(sid[x[0].strip()], x[1].strip())
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    cos = np.einsum("nkd,nd->nk", e[items], e[target])
    exact, rel = items == target[:, None], np.take_along_axis(related, items, 1)
    everything = (e @ e.T)[~np.eye(n_sids, dtype=bool)]
    print("  threshold  catalogue pairs above  groups with a signal  credited per group  related: credited / other candidates")
    for th in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        near = (cos >= th) & ~exact
        reward = np.where(exact, 1.0, np.where(near, 0.3, 0.0))
        rest = ~near & ~exact
        print(f"  {th:.2f}       {100 * (everything >= th).mean():6.2f}%                {100 * (reward.std(1) > 0).mean():5.1f}%"
              f"                {near.sum(1).mean():5.2f}               {100 * rel[near].mean():5.1f}% / {100 * rel[rest].mean():4.1f}%")
    print("\n  Examples: a random target and its candidate closest to each similarity")
    for k in np.random.default_rng(1).choice(np.where(~hit)[0], 4, replace=False):
        print(f"    target: {title[target[k]][:90]}")
        for want in (0.9, 0.8, 0.7, 0.6):
            j = np.abs(cos[k] - want).argmin()
            print(f"      {cos[k, j]:.2f}  {title[items[k, j]][:90]}")


if __name__ == "__main__":
    main()
