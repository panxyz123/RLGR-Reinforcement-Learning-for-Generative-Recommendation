"""Out-of-rollout anchor: keep the relative order of items GRPO never samples close to the SFT model.

Method from Better Rankers, Worse Retrievers (https://arxiv.org/pdf/2611.22838, Section 5.1), written from the paper; the
authors released no code. For each prompt, draw a set A of M items outside the rollout, at every step, and add
    lambda * KL(q0 || q),   q0 = softmax over A of the SFT scores,   q = softmax over A of the policy scores
to the loss. An item's score is the sum of its three SID token log-probabilities. Adding a constant to all scores in A
costs nothing, so probability can still move to the head; only the order and gaps within A are held.

Scope of the draw:
  near   as in the paper: M/2 items that share the first two SID codes with a rollout candidate, M/2 that share only
         the first. If there are too few, the rest comes from the other near items, then from the whole catalogue.
  mixed  M/2 near items and M/2 from the whole catalogue. Our variant: near items never cover first codes that the
         rollout does not visit.
"""
import csv

import torch
import torch.nn.functional as F

SCOPES = ("near", "mixed")


class Anchors:
    def __init__(self, tokenizer, info_file, weight, size=16, scope="near", seed=42):
        assert weight > 0 and size >= 2 and size % 2 == 0 and scope in SCOPES
        with open(info_file, newline="") as f:
            sids = sorted({row[0].strip() for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)})
        ids = [tokenizer(s, add_special_tokens=False)["input_ids"] for s in sids]
        assert all(len(x) == 3 for x in ids), "every SID must be 3 tokens"
        self.tokens = torch.tensor(ids)  # (N, 3)
        self.row = {tuple(x): i for i, x in enumerate(ids)}
        self.a = torch.unique(self.tokens[:, 0], return_inverse=True)[1]
        self.ab = torch.unique(self.tokens[:, :2], dim=0, return_inverse=True)[1]
        self.weight, self.size, self.scope, self.seed = weight, size, scope, seed
        self.step, self.calls = None, 0

    def draw(self, completion_ids, G, step):
        """Rows (B, M) of anchor items for B groups of G rollouts. Uses its own random stream, a function of the seed and
        the step, so rollouts see the same random numbers as without anchors and resumed runs draw the same items."""
        self.calls = self.calls + 1 if step == self.step else 0
        self.step = step
        gen = torch.Generator().manual_seed(self.seed * 1_000_003 + step * 1_009 + self.calls)
        rows = torch.tensor([self.row.get(tuple(x), -1) for x in completion_ids[:, :3].tolist()]).view(-1, G)
        half, out = self.size // 2, []
        for r in rows:
            r = r[r >= 0]
            used = torch.zeros(len(self.a), dtype=torch.bool)
            used[r] = True
            ab, a = torch.isin(self.ab, self.ab[r]), torch.isin(self.a, self.a[r])
            u = torch.rand(len(self.a), generator=gen)  # in [0, 1): random order within a tier
            tier = torch.where(ab, 1.0, torch.where(a, 2.0, 0.0))
            near2 = torch.where(ab & ~used, u, -1.0)
            n2 = min(half if self.scope == "near" else half // 2, int((near2 >= 0).sum()))
            tier[near2.topk(n2).indices] = 3.0
            score = torch.where(used, -1.0, tier + u)
            if self.scope == "near":
                pick = score.topk(self.size).indices
            else:
                pick = score.topk(half).indices
                rest = u.clone()
                rest[used] = -1.0
                rest[pick] = -1.0
                pick = torch.cat([pick, rest.topk(self.size - half).indices])
            out.append(pick)
        return torch.stack(out)

    def append(self, input_ids, attention_mask, C, G, rows, pad_id):
        """Add the M anchors of each group after its G rollouts, padded to the completion length C."""
        P, B, M = input_ids.shape[1] - C, len(rows), self.size
        assert C >= 3
        comp = torch.full((B, M, C), pad_id, dtype=input_ids.dtype, device=input_ids.device)
        comp[:, :, :3] = self.tokens[rows].to(comp)
        ok = torch.zeros_like(comp).to(attention_mask)
        ok[:, :, :3] = 1
        first = lambda x: x[::G, None, :P].expand(B, M, P)  # noqa: E731
        ids = torch.cat([input_ids.view(B, G, -1), torch.cat([first(input_ids), comp], 2)], 1)
        mask = torch.cat([attention_mask.view(B, G, -1), torch.cat([first(attention_mask), ok], 2)], 1)
        return ids.flatten(0, 1), mask.flatten(0, 1)

    def split(self, logps, G):
        """Rollout log-probabilities (B * G, C), and anchor scores (B, M)."""
        x = logps.view(-1, G + self.size, logps.shape[1])
        return x[:, :G].flatten(0, 1), x[:, G:, :3].sum(2)


def anchor_kl(ref, policy):
    """Mean over prompts of KL(q0 || q)."""
    return F.kl_div(policy.float().log_softmax(1), ref.float().log_softmax(1), log_target=True, reduction="batchmean")
