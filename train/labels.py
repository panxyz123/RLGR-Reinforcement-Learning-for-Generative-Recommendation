"""Corrected reward labels for MiniOneRec rl.py.

rl.py looks the target up through history2target, one dict for all three prompt types plus the validation rows, keyed by the
history. The last target written wins, so (sizes: tests/test_labels.py)
- rows with the same history are all rewarded against one of their next items, and the others are penalized as misses;
- validation targets replace training targets;
- a history of one item written as a title has the same key as the prompt that asks for the SID of that title, so title
  prompts are rewarded against the next item of that history instead of the item they describe.

own   the correction: every training row is rewarded against its own target, as the reward is defined. No other change.
all   the correction plus a different reward: every next item seen after the same prompt in the training data is a hit.

The reward values are those of rl.py's "ranking" reward: 1 for a hit; a miss at rank i gets -(1 / log2(i + 2)) / sum, but
only in groups with at least one hit. rank_penalty=False drops the second part (P3-22): 1 for a hit, 0 otherwise, so that all
misses of a group are penalized equally after normalization instead of the most probable ones most.
"""
import collections
import math
import random

MODES = ("own", "all")
COLUMN = "own_target"  # dataset column that carries each row's target to the reward functions


def strip(sid):
    return sid.strip('\n" ')


class Answers:
    """Prompt -> set of correct SIDs. watch() wraps an upstream dataset class so that each training instance adds its samples."""

    def __init__(self, train_file, mode):
        assert mode in MODES
        self.train_file, self.mode, self.sets = train_file, mode, collections.defaultdict(set)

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

    def prepare(self, dataset, prompt2history, history2target):
        """Add each row's own target as a column, and report how often rl.py's label differs from it."""
        prompts, own = dataset["prompt"], [strip(c) for c in dataset["completion"]]
        wrong = sum(strip(history2target[prompt2history[p]]) != t for p, t in zip(prompts, own))
        several = sum(len(self.sets[p]) > 1 for p in prompts)
        print(f"[labels] mode {self.mode}: {len(prompts)} training prompts; upstream rewards {wrong} against another item than "
              f"their own target; {several} have several next items in training", flush=True)
        return dataset.add_column(COLUMN, own)

    def rewards(self, G, rank_penalty=True):
        discount = [1 / math.log2(i + 2) for i in range(G)]
        penalty = [-x / sum(discount) for x in discount]

        def hits(prompts, completions, own):
            if self.mode == "own":
                return [strip(c) == t for c, t in zip(completions, own, strict=True)]
            return [strip(c) in self.sets[p] for p, c in zip(prompts, completions, strict=True)]

        def rule_reward(prompts, completions, **kw):
            return [float(h) for h in hits(prompts, completions, kw[COLUMN])]

        def ndcg_rule_reward(prompts, completions, **kw):
            h, out = hits(prompts, completions, kw[COLUMN]), []
            for g in range(0, len(h), G):
                group = h[g:g + G]
                out += [0.0 if x or not any(group) else penalty[i] for i, x in enumerate(group)]
            return out

        return [rule_reward, ndcg_rule_reward] if rank_penalty else [rule_reward]
