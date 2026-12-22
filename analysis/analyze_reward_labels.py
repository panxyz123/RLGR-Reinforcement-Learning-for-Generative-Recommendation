"""Size and effect of two label issues in MiniOneRec rl.py. CPU only.

rl.py looks up the target of a prompt through history2target, a dict keyed by the purchase history. It is filled from the
training rows and then updated with the validation rows, so for each history the last target written wins:
1. rows that share a history are all rewarded against one of their targets;
2. histories that also occur in validation take their target from validation.
Here the dict is rebuilt from the CSV files with the same key and order. The auxiliary tasks use other keys (titles).

Changes are run minus base in percentage points, 95% interval clustered by user.
Usage: python analysis/analyze_reward_labels.py [--runs grpo_base_s1728 grpo_base_seed1_s1728] [--repo <MiniOneRec>]
"""
import argparse
import ast
import collections
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import BINS, clustered, show  # noqa: E402
from analysis.plot_curves import METRICS, load  # noqa: E402
from rlgr_paths import REPO  # noqa: E402


def read(repo, split):
    """(user, history key, target SID) per row."""
    path = os.path.join(repo, "data", "Amazon", split, "Office_Products_5_2016-10-2018-11.csv")
    with open(path, newline="") as f:
        return [(r["user_id"], "::".join(ast.literal_eval(r["history_item_sid"])), r["item_sid"].strip()) for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="sft_full")
    ap.add_argument("--runs", nargs="+", default=["grpo_base_s1728", "grpo_base_seed1_s1728"])
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()

    train, valid, test = (read(a.repo, s) for s in ("train", "valid", "test"))
    from_train = {h: t for _, h, t in train}
    used = {**from_train, **{h: t for _, h, t in valid}}
    pop = collections.Counter(t for _, _, t in train)
    group = lambda t: next(i for i, (_, lo, hi, _) in enumerate(BINS) if lo <= pop[t] <= hi)  # noqa: E731
    mix = lambda ts: " / ".join(f"{100 * np.mean([group(t) == k for t in ts]):.0f}" for k in range(3))  # noqa: E731

    wrong = [(h, t) for _, h, t in train if used[h] != t]
    size = collections.Counter(h for _, h, _ in train)
    print("1. One target per history")
    print(f"  training rows rewarded against another target: {len(wrong)} of {len(train)} ({100 * len(wrong) / len(train):.1f}%)")
    print(f"    of these, by another training row only: {sum(from_train[h] == used[h] for h, _ in wrong)}; by a validation row: {sum(from_train[h] != used[h] for h, _ in wrong)}")
    single = [h for h, _ in wrong if "::" not in h]
    print(f"    history is a single item: {len(single)} rows ({100 * len(single) / len(wrong):.0f}%); most rows sharing one history: {max(size.values())}")
    print(f"  popularity of targets, rare / mid / popular: all rows {mix([t for *_, t in train])}, "
          f"own targets of mislabeled rows {mix([t for _, t in wrong])}, targets used instead {mix([used[h] for h, _ in wrong])}")

    shared = {h for _, h, _ in valid} & set(from_train)
    print("\n2. Validation targets in the training reward")
    print(f"  training histories that also occur in validation: {len(shared)}; target changed: {sum(used[h] != from_train[h] for h in shared)}")
    both = np.array([h in from_train for _, h, _ in valid])
    leak = both & np.array([used[h] == t for _, h, t in valid])
    user = np.array([u for u, _, _ in valid])
    print(f"  validation sequences with such a history: {both.sum()} of {len(valid)}; their own target is the training label for {leak.sum()} (leaked)")
    metrics = {k: METRICS[k] for k in ("NDCG@10", "hit@500")}
    cells = lambda run, split, u, m: "  ".join(  # noqa: E731
        f"{k} {show(clustered(f(load(run, split)[0]) - f(load(a.base, split)[0]), u, m))}" for k, f in metrics.items())
    for run in a.runs:
        print(f"  {run}: leaked {cells(run, 'valid', user, leak)} | the rest {cells(run, 'valid', user, ~leak)}")

    print("\n3. Does either issue explain the recall loss on test?")
    user = np.array([u for u, _, _ in test])
    mid = np.array([group(t) == 1 for *_, t in test])
    known = np.array([h in from_train for _, h, _ in test])  # validation-only histories are never training prompts
    same = known & np.array([used.get(h) == t for _, h, t in test])
    targets = collections.defaultdict(set)
    for _, h, t in train:
        targets[h].add(t)
    other_label = known & ~same & np.array([t in targets[h] for _, h, t in test])
    parts = [
        ("history not in training", ~known),
        ("history in training, label used is the test target", same),
        ("history in training, test target overwritten", other_label),
        ("history in training, test target never its label", known & ~same & ~other_label),
    ]
    for run in a.runs:
        print(f"  {run}")
        for name, m in parts:
            print(f"    {name:52} n={m.sum():4}  {cells(run, 'test', user, m)}")
            print(f"    {'  of which mid-popularity targets':52} n={(m & mid).sum():4}  {cells(run, 'test', user, m & mid)}")


if __name__ == "__main__":
    main()
