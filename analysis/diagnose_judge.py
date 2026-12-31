"""What did the judge of P3-23 change in the training signal? CPU only. Written on Dec 30, 2026 after the test results, as an
explanation of them, not as a test fixed in advance.

Uses the 2,000 training rows and SFT top 16 of analyze_negatives.py as a stand-in for the rollouts, and the reward and scaling
of train/labels.py, train/judge.py and run_grpo.py. For corrected-label GRPO without and with the judge it reports, per prompt,
the sum of the positive and of the negative advantages, i.e. how strongly candidates are pushed up and down, split into groups
that contain the target and groups that do not. The second part compares training logs.

Usage: python analysis/diagnose_judge.py [--repo <MiniOneRec>]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlgr_paths import DUMPS, REPO, RUNS  # noqa: E402
from train.judge import Judge  # noqa: E402
from train.labels import COLUMN, Answers  # noqa: E402

G = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    train = os.path.join(a.repo, "data", "Amazon", "train", "Office_Products_5_2016-10-2018-11.csv")
    with open(train, newline="") as f:
        rows = list(csv.DictReader(f))
    z = np.load(os.path.join(DUMPS, "topk_sft_full_train_2000.npz"))
    judge = Judge(train, 0.3)
    own = Answers(train, "own").rewards(G)
    signal = {"without judge": own, "with judge": judge.rewards(*own)}
    hit = (z["items"][:, :G] == z["target"][:, None]).any(1)
    print(f"{len(hit)} next-item prompts, target among the 16 candidates in {100 * hit.mean():.1f}%\n")
    print("Sum of advantages per prompt      groups with the target    groups without it    all")
    down = {}
    for name, funcs in signal.items():
        adv = []
        for row, items, target in zip(z["row"], z["items"][:, :G], z["target"]):
            # the prompt text only has to carry the history the way rl.py writes it
            text = f"The user has interacted with items {', '.join(eval(rows[row]['history_item_sid']))} in chronological order."
            kw = dict(prompts=[text] * G, completions=[z["sids"][i] + "\n" for i in items], **{COLUMN: [str(z["sids"][target])] * G})
            r = np.sum([f(**kw) for f in funcs], axis=0)
            x = (r - r.mean()) / (r.std(ddof=1) + 1e-4)
            adv.append(x * (max(r.max(), 0) if name == "with judge" else 1))
        adv = np.array(adv)
        for label, part in (("up", adv.clip(min=0)), ("down", adv.clip(max=0))):
            v = part.sum(1)
            print(f"  {name:14} {label:5}            {v[hit].mean():+8.2f}              {v[~hit].mean():+8.2f}         {v.mean():+8.2f}")
        down[name] = (adv < 0).sum(1)
    for name, n in down.items():
        print(f"  {name:14} candidates pushed down per prompt: {n[hit].mean():.1f} with the target, {n[~hit].mean():.1f} without, {n.mean():.1f} in all")

    print("\nTraining logs, mean over each quarter of the run")
    for name, run in (("without judge", "grpo_own_seed1"), ("with judge", "grpo_judge_seed1")):
        with open(os.path.join(RUNS, run + ".jsonl")) as f:
            log = [json.loads(x) for x in f if x.strip()]
        q = np.array_split(log, 4)
        found = "judge_groups_hit" if "judge_groups_hit" in log[0] else None
        print(f"  {name:14} KL to SFT " + " ".join(f"{np.mean([x['kl_to_sft'] for x in p]):6.1f}" for p in q) + "   groups with the target "
              + " ".join(f"{100 * np.mean([x[found] if found else 1 - x['frac_groups_zero_variance'] for x in p]):5.1f}%" for p in q))


if __name__ == "__main__":
    main()
