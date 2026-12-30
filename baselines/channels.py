"""Traditional retrieval channels. Each maps purchase histories to a score for every SID, higher is better.

Input is the same as for the generative models: the last 10 purchases at most, nothing else. Items that share a SID are
merged by taking the higher score, because the generative models rank SIDs. Purchased items are not removed (some test
targets are repeat purchases, and the generative models do not remove them either).
"""
import ast
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NAME = "Office_Products_5_2016-10-2018-11"
LEN = 10  # longest history in the data


class Data:
    """hist (rows, 10) holds item ids, the latest purchase last, padded on the left with n_items."""

    def __init__(self, repo):
        self.base = base = os.path.join(repo, "data", "Amazon")
        with open(os.path.join(base, "info", NAME + ".txt")) as f:
            info = [line.rstrip("\n").split("\t") for line in f]
        assert [int(x[-1]) for x in info] == list(range(len(info))), "item ids must be 0..n-1 in file order"
        sids = list(dict.fromkeys(x[0].strip() for x in info))  # same order as eval_exact.py
        row = {s: i for i, s in enumerate(sids)}
        self.n_items, self.n_sids = len(info), len(sids)
        self.sid = np.array([row[x[0].strip()] for x in info])  # item id -> SID row
        emb = np.load(os.path.join(base, "index", "Office_Products.emb-qwen-td.npy")).astype(np.float32)
        self.emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        for split in ("train", "valid", "test"):
            with open(os.path.join(base, split, NAME + ".csv"), newline="") as f:
                rows = list(csv.DictReader(f))
            hist = np.full((len(rows), LEN), self.n_items)
            for i, r in enumerate(rows):
                h = ast.literal_eval(r["history_item_id"])
                assert 0 < len(h) <= LEN
                hist[i, LEN - len(h):] = h
            item = np.array([int(r["item_id"]) for r in rows])
            assert all(info[t][0].strip() == r["item_sid"].strip() for t, r in zip(item, rows))
            setattr(self, split, dict(hist=hist, item=item, target=self.sid[item], user=np.array([r["user_id"] for r in rows])))

    def to_sids(self, scores):
        """Scores per item to scores per SID: the maximum over the items that share it."""
        out = np.full((len(scores), self.n_sids), -np.inf, np.float32)
        order = np.argsort(self.sid, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(self.sid[order]) > 0])
        out[:, self.sid[order][starts]] = np.maximum.reduceat(scores[:, order], starts, axis=1)
        return out


def decayed(hist, n_items, decay):
    """(rows, items): each purchase weighted by decay^(number of later purchases); a repeated item adds up."""
    w = np.zeros((len(hist), n_items + 1), np.float32)
    np.add.at(w, (np.arange(len(hist))[:, None], hist), decay ** np.arange(LEN - 1, -1, -1, dtype=np.float32))
    return w[:, :n_items]


def popularity(train, n_items):
    return np.bincount(train["item"], minlength=n_items).astype(np.float32)


def item_cf(train, n_items, decay, damp, backward):
    """Item-to-item matrix: how often t was bought after h within 10 purchases. Every row of the training file adds its own
    target only, so an ordered pair of one user counts once. decay: weight per purchase in between; damp: exponent on the
    popularity of t; backward: weight of the reverse order."""
    sim = np.zeros((n_items + 1, n_items), np.float32)
    w = decay ** np.arange(LEN - 1, -1, -1, dtype=np.float32)
    np.add.at(sim, (train["hist"], train["item"][:, None]), np.broadcast_to(w, train["hist"].shape))
    sim = sim[:n_items]
    sim = sim + backward * sim.T
    freq = popularity(train, n_items) + np.bincount(train["hist"][train["hist"] < n_items], minlength=n_items)
    return sim / np.sqrt(np.maximum(freq, 1))[:, None] / np.maximum(freq, 1) ** damp


class SASRec(nn.Module):
    """Self-attentive sequential recommendation (https://arxiv.org/abs/1808.09781) with tied item embeddings, trained with
    softmax cross-entropy over the whole catalogue instead of sampled negatives, which is the stronger variant."""

    def __init__(self, n_items, dim, dropout, layers=2, heads=2):
        super().__init__()
        self.n = n_items
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=n_items)
        self.pos = nn.Embedding(LEN, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm, self.drop = nn.LayerNorm(dim), nn.Dropout(dropout)
        self.bias = nn.Parameter(torch.zeros(n_items))
        nn.init.normal_(self.item.weight, 0, 0.02)
        nn.init.normal_(self.pos.weight, 0, 0.02)
        with torch.no_grad():
            self.item.weight[n_items] = 0
        self.register_buffer("causal", torch.triu(torch.ones(LEN, LEN, dtype=torch.bool), 1))

    def forward(self, hist):
        pad = hist == self.n
        mask = self.causal | pad[:, None, :]  # no attention to later purchases or padding
        mask = mask & ~torch.eye(LEN, dtype=torch.bool, device=hist.device)  # padding may see itself, else softmax is NaN
        mask = mask.repeat_interleave(self.enc.layers[0].self_attn.num_heads, 0)
        x = self.enc(self.drop(self.item(hist) + self.pos.weight), mask=mask)
        return self.norm(x[:, -1]) @ self.item.weight[: self.n].T + self.bias


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def sasrec_scores(model, hist, batch=1024):
    """Log-probabilities over items."""
    model.eval()
    dev = next(model.parameters()).device
    return np.concatenate([model(torch.as_tensor(hist[i:i + batch], device=dev)).float().log_softmax(1).cpu().numpy()
                           for i in range(0, len(hist), batch)])


def train_sasrec(train, n_items, dim, dropout, lr, seed, epochs, on_epoch=None, batch=256):
    """on_epoch(epoch, model) returns True to stop. Without it, train for a fixed number of epochs."""
    torch.manual_seed(seed)
    dev, rng = device(), np.random.default_rng(seed)
    model = SASRec(n_items, dim, dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    hist, item = torch.as_tensor(train["hist"], device=dev), torch.as_tensor(train["item"], device=dev)
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in np.array_split(rng.permutation(len(hist)), max(1, len(hist) // batch)):
            idx = torch.as_tensor(idx, device=dev)
            loss = F.cross_entropy(model(hist[idx]), item[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if on_epoch and on_epoch(epoch, model):
            break
    return model
