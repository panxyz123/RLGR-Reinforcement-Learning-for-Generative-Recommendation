"""Partial credit in the GRPO reward from a frozen co-purchase table (P3-23). Chosen by analysis/select_judge.py.

Why: candidates that resemble the target are penalized as misses, although many are what other users bought after a similar
history, and that costs recall. The judge spares candidates that the training data support for this history.

Table    item-to-item co-purchase counts of the training rows, damped by item popularity (baselines/channels.py), with the
         settings of results/traditional/chosen.json. Built once from the training file only and never updated.
Approval a candidate is approved if it is among the judge's top 20 of the whole catalogue for the prompt's history, not merely
         the best of the 16 candidates. Prompts that ask for the SID of a title or description have no history: no approval.
Reward   1 for the row's own target; credit * (1 - (rank - 1) / 20) for an approved miss, and no rank penalty; other misses
         as before: the rank penalty in groups with a hit, 0 otherwise.
Scale    GRPO divides each group by its standard deviation, which would make any credit in a group without a hit as strong as a
         hit. The normalized advantages of each group are therefore multiplied by its largest reward (run_grpo.py): 1 with a
         hit, at most credit without.
"""
import ast
import csv
import json
import os

import numpy as np

from baselines import channels as ch
from rlgr_paths import TRADITIONAL
from train.labels import COLUMN, strip

TOP, DAMP = 20, 0.5
NO_HISTORY = ("Which item has the title:", "An item can be described as follows:")


def between(prompt, left, right):
    return prompt.split(left, 1)[1].rsplit(right, 1)[0]


class Judge:
    def __init__(self, train_file, credit, batch=2048):
        assert 0 < credit < 1
        self.credit = credit
        d = ch.Data(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(train_file))))))
        with open(os.path.join(TRADITIONAL, "chosen.json")) as f:
            setting = {**json.load(f)["item_cf"], "damp": DAMP}
        table = ch.item_cf(d.train, d.n_items, **setting)
        with open(train_file, newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(d.train["hist"])
        names = np.empty(d.n_sids, object)
        with open(os.path.join(d.base, "info", ch.NAME + ".txt")) as f:
            for i, line in enumerate(f):
                names[d.sid[i]] = line.split("\t")[0].strip()
        pop = np.bincount(d.train["target"], minlength=d.n_sids)
        by_pop = np.argsort(-pop, kind="stable")  # ties go to the more popular SID, as in select_judge.py
        self.row, self.top = {}, []
        for s in range(0, len(rows), batch):
            score = d.to_sids(ch.decayed(d.train["hist"][s:s + batch], d.n_items, setting["decay"]) @ table)
            order = by_pop[np.argsort(-score[:, by_pop], axis=1, kind="stable")[:, :TOP]]
            good = np.take_along_axis(score, order, 1) > 0  # never bought together: no support, whatever the rank
            for r, o, g in zip(rows[s:s + batch], order, good):
                sids = ", ".join(ast.literal_eval(r["history_item_sid"]))
                titles = ", ".join(f'"{t}"' for t in ast.literal_eval(r["history_item_title"]))
                for key in (("sid", sids), ("title", titles)):
                    self.row.setdefault(key, len(self.top))
                self.top.append({n: credit * (1 - k / TOP) for k, (n, ok) in enumerate(zip(names[o], g)) if ok})
        print(f"[judge] co-purchase {setting}, credit up to {credit}, top {TOP}; "
              f"{np.mean([len(t) for t in self.top]):.1f} approved items per training row", flush=True)

    def approved(self, prompt):
        """SID -> credit for a training prompt of rl.py."""
        if "interacted with items " in prompt:
            return self.top[self.row["sid", between(prompt, "interacted with items ", " in chronological order")]]
        if "historical interactive items: " in prompt:
            return self.top[self.row["title", between(prompt, "historical interactive items: ", ", can you recommend")]]
        assert any(x in prompt for x in NO_HISTORY), f"unknown prompt type: {prompt[:200]}"
        return {}

    def rewards(self, rule, rank):
        """Wraps the two reward functions of labels.py."""
        def credits(prompts, completions, own):
            return [0.0 if strip(c) == t else self.approved(p).get(strip(c), 0.0) for p, c, t in zip(prompts, completions, own, strict=True)]

        def rule_reward(prompts, completions, **kw):
            return [max(r, c) for r, c in zip(rule(prompts, completions, **kw), credits(prompts, completions, kw[COLUMN]))]

        def ndcg_rule_reward(prompts, completions, **kw):
            return [0.0 if c > 0 else r for r, c in zip(rank(prompts, completions, **kw), credits(prompts, completions, kw[COLUMN]))]

        return [rule_reward, ndcg_rule_reward]
