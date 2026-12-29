"""Softmax DPO (S-DPO, https://arxiv.org/abs/2406.09215) on the GRPO trainer: same data, model, optimizer and logging, but no
rollouts and no reward. With beam negatives the rollouts come back, but only to supply the negatives.

For each prompt the positive is the row's own target. The negatives are either
  random  catalogue items, drawn again at every step, or
  beam    the policy's own rollouts, produced by the same code and settings as the GRPO rollouts (16 constrained sampled
          beams). The target is removed if it is among them, otherwise the last beam is, so 15 remain, best first.
Only the source of the negatives differs between the two; loss, positives, number of negatives, data and steps are the same.
With s(i) the log-probability of the three SID tokens of item i and d(i) = s_policy(i) - s_sft(i), the loss is
    log(1 + sum over negatives j of exp(beta * (d(j) - d(target))))
so a prompt always gives a signal, and only the change relative to the SFT model counts.
"""
import csv

import torch
import torch.nn.functional as F


class Pairs:
    def __init__(self, tokenizer, info_file, negatives=15, seed=42):
        with open(info_file, newline="") as f:
            sids = sorted({row[0].strip() for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)})
        ids = [tokenizer(s, add_special_tokens=False)["input_ids"] for s in sids]
        assert all(len(x) == 3 for x in ids), "every SID must be 3 tokens"
        self.tokens, self.row = torch.tensor(ids), {s: i for i, s in enumerate(sids)}  # (N, 3)
        self.of_tokens = {tuple(x): i for i, x in enumerate(ids)}
        assert len(self.of_tokens) == len(ids)
        self.negatives, self.seed, self.step, self.calls = negatives, seed, None, 0

    def draw(self, targets, step):
        """(B, 1 + negatives) item rows, the target first. Negatives are distinct and never the target. The random stream is a
        function of the seed and the step, so a resumed run draws the same items."""
        self.calls = self.calls + 1 if step == self.step else 0
        self.step = step
        gen = torch.Generator().manual_seed(self.seed * 1_000_003 + step * 1_009 + self.calls)
        out = []
        for t in targets:
            t, others = self.row[t], torch.randperm(len(self.tokens) - 1, generator=gen)[: self.negatives]
            out.append(torch.cat([torch.tensor([t]), others + (others >= t)]))  # skip over the target's own row
        return torch.stack(out)

    def from_beams(self, targets, step, completions):
        """Like draw, with the negatives taken from completions (B * G, >= 3), G = 1 + negatives beams per prompt, best first.
        Random items only fill in for duplicates or invalid SIDs. Also returns the share of prompts whose beams held the
        target and the mean number of random fillers per prompt."""
        spare = self.draw(targets, step)
        out, found, filled = [], 0, 0
        for t, row, beams in zip(targets, spare.tolist(), completions[:, :3].cpu().view(len(targets), -1, 3).tolist()):
            t = self.row[t]
            items = list(dict.fromkeys(self.of_tokens[tuple(b)] for b in beams if tuple(b) in self.of_tokens))
            found += t in items
            items = [i for i in items if i != t][: self.negatives]
            fill = [i for i in row[1:] if i not in items][: self.negatives - len(items)]
            filled += len(fill)
            out.append([t] + items + fill)
        return torch.tensor(out), found / len(targets), filled / len(targets)


def sdpo_loss(policy, ref, beta):
    """Scores (B, 1 + negatives) with the target first; mean loss over prompts."""
    d = policy.float() - ref.float()
    return F.softplus((beta * (d[:, 1:] - d[:, :1])).logsumexp(1)).mean()
