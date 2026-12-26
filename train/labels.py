"""Corrected reward labels: every next item seen after a prompt in the training data counts as a hit.

MiniOneRec rl.py looks the target up through history2target, one dict for all three prompt types plus the validation rows,
keyed by the history. The last target written wins, so (sizes: analysis/analyze_reward_labels.py)
- rows with the same history are all rewarded against one of their next items, and the others are penalized as misses;
- validation targets replace training targets;
- a history of one item written as a title has the same key as the prompt that asks for the SID of that title, so one of the
  two tasks is rewarded against the other's answer.
Here the answers are collected per prompt, from the training datasets only. The reward values are those of rl.py's "ranking"
reward: 1 for a hit; a miss at rank i gets -(1 / log2(i + 2)) / sum, but only in groups with at least one hit.
"""
import collections
import math
import random


def strip(sid):
    return sid.strip('\n" ')


class Answers:
    """Prompt -> set of correct SIDs. watch() wraps an upstream dataset class so that each training instance adds its samples."""

    def __init__(self, train_file):
        self.train_file, self.sets, self.changed = train_file, collections.defaultdict(set), None

    def watch(self, cls, full_file=False):
        answers = self

        class Watched(cls):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                source = a[0] if a else kw.get("train_file", kw.get("item_file"))
                if not full_file and source != answers.train_file:
                    return  # the validation copy that rl.py builds for the trainer
                data = self
                if kw.get("sample", -1) > 0 and "train_file" in cls.__init__.__code__.co_varnames:
                    state = random.getstate()  # a subsample would miss answers from the rows it leaves out
                    data = cls(*a, **{**kw, "sample": -1})
                    random.setstate(state)
                for i in range(len(data)):
                    x = data[i]
                    answers.sets[x["prompt"]].add(strip(x["completion"]))

        Watched.__name__ = cls.__name__
        return Watched

    def report(self, prompts, prompt2history, history2target):
        """How often rl.py's label differs from the answers here, over the training prompts."""
        wrong = sum(strip(history2target[prompt2history[p]]) not in self.sets[p] for p in prompts)
        several = sum(len(self.sets[p]) > 1 for p in prompts)
        print(f"[labels] {len(prompts)} training prompts: {several} have several correct items; for {wrong} the upstream label "
              "is none of them", flush=True)

    def rewards(self, G):
        discount = [1 / math.log2(i + 2) for i in range(G)]
        penalty = [-x / sum(discount) for x in discount]

        def hits(prompts, completions):
            return [strip(c) in self.sets[p] for p, c in zip(prompts, completions, strict=True)]

        def rule_reward(prompts, completions, **kw):
            return [float(h) for h in hits(prompts, completions)]

        def ndcg_rule_reward(prompts, completions, **kw):
            h, out = hits(prompts, completions), []
            for g in range(0, len(h), G):
                group = h[g:g + G]
                out += [0.0 if x or not any(group) else penalty[i] for i, x in enumerate(group)]
            return out

        return [rule_reward, ndcg_rule_reward]
