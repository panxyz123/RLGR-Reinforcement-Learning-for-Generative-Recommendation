"""Exact full-catalogue scoring: compute log p of every SID for each user and rank directly, independent of beam width.

Method: append the SID prefix tree (level 1 and 2 nodes) to the prompt as one sequence, and use a 4D attention mask so
each node sees only the prompt and its own ancestors. One forward pass gives the conditionals for all three levels.
Item score = sum of log p over the three SID tokens (normalized over the full vocabulary, excluding the trailing newline and EOS).

Metrics:
  hit@K, NDCG@10    exact ranking on the chosen split
  entropy_nats      entropy of the item distribution normalized over the catalogue, averaged over users
  valid_sid_mass    total probability on valid SIDs without constraints, averaged over users
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlgr_paths import EVAL, REPO  # noqa: E402

KS = [1, 5, 10, 16, 50, 100, 200, 500]


class Trie:
    def __init__(self, tok, info_file):
        sids = list(dict.fromkeys(line.split("\t")[0].strip() for line in open(info_file)))
        ids = [tok.encode(s, add_special_tokens=False) for s in sids]
        bad = [s for s, i in zip(sids, ids) if len(i) != 3]
        assert not bad, f"{len(bad)} SIDs are not 3 tokens, e.g. {bad[:3]}; is the SID vocabulary missing from the tokenizer?"
        self.row = {s: n for n, s in enumerate(sids)}
        l1 = {a: n for n, a in enumerate(dict.fromkeys(i[0] for i in ids))}
        l2 = {ab: n for n, ab in enumerate(dict.fromkeys((i[0], i[1]) for i in ids))}
        self.n1, self.n2 = len(l1), len(l2)
        self.nodes = torch.tensor(list(l1) + [b for _, b in l2])
        self.parent = torch.tensor([l1[a] for a, _ in l2])
        self.l1_tok = torch.tensor(list(l1))
        self.l2_tok = torch.tensor([b for _, b in l2])
        self.item_l2 = torch.tensor([l2[(i[0], i[1])] for i in ids])
        self.item_tok = torch.tensor([i[2] for i in ids])


@torch.inference_mode()
def score(model, trie, prompts, pad_id, device, chunk=512):
    """Return log p with shape (batch, n_sid)."""
    B, P = len(prompts), max(map(len, prompts))
    n1, n2 = trie.n1, trie.n2
    T = P + n1 + n2
    ids = torch.full((B, T), pad_id, device=device)
    pos = torch.zeros((B, T), dtype=torch.long, device=device)
    real = torch.zeros((B, P), dtype=torch.bool, device=device)
    for b, p in enumerate(prompts):
        ids[b, P - len(p) : P] = torch.tensor(p, device=device)
        pos[b, P - len(p) : P] = torch.arange(len(p), device=device)
        pos[b, P : P + n1] = len(p)
        pos[b, P + n1 :] = len(p) + 1
        real[b, P - len(p) :] = True
    ids[:, P:] = trie.nodes.to(device)

    mask = torch.zeros((B, 1, T, T), dtype=torch.bool, device=device)
    causal = torch.ones((P, P), dtype=torch.bool, device=device).tril()
    mask[:, 0, :P, :P] = causal & real[:, None, :]
    mask[:, 0, P:, :P] = real[:, None, :]
    mask[:, 0, P + n1 + torch.arange(n2, device=device), P + trie.parent.to(device)] = True
    mask[:, 0, torch.arange(T, device=device), torch.arange(T, device=device)] = True

    h = model.model(input_ids=ids, position_ids=pos, attention_mask=mask, use_cache=False).last_hidden_state
    h = h[:, P - 1 :].float()  # last prompt token plus all nodes
    W = model.lm_head.weight.float()

    def gather(hid, node_idx, tok):
        """log p(tok | node), normalized over the full vocabulary in chunks."""
        uniq = hid.shape[1]
        logz = torch.cat([(hid[:, i : i + chunk] @ W.T).logsumexp(-1) for i in range(0, uniq, chunk)], 1)
        out = [(hid[:, node_idx[i : i + chunk]] * W[tok[i : i + chunk]]).sum(-1) for i in range(0, len(tok), chunk)]
        return torch.cat(out, 1) - logz[:, node_idx]

    to = lambda x: x.to(device)
    lp1 = gather(h[:, :1], torch.zeros(n1, dtype=torch.long, device=device), to(trie.l1_tok))
    lp2 = gather(h[:, 1 : 1 + n1], to(trie.parent), to(trie.l2_tok)) + lp1[:, to(trie.parent)]
    return gather(h[:, 1 + n1 :], to(trie.item_l2), to(trie.item_tok)) + lp2[:, to(trie.item_l2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True, help="name recorded in the results")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N rows; 0 means all")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", default=EVAL)
    a = ap.parse_args()

    sys.path.insert(0, a.repo)
    from data import EvalSidDataset  # same prompt as the official evaluate.py

    name = "Office_Products_5_2016-10-2018-11"
    base = os.path.join(a.repo, "data", "Amazon")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    trie = Trie(tok, os.path.join(base, "info", name + ".txt"))
    ds = EvalSidDataset(
        train_file=os.path.join(base, a.split, name + ".csv"), tokenizer=tok, max_len=2560,
        category="office products", test=True, K=0, seed=42,
    )
    n = min(a.limit or len(ds), len(ds))
    prompts = [ds[i]["input_ids"] for i in range(n)]
    target = torch.tensor([trie.row[str(s).strip()] for s in ds.data["item_sid"].iloc[:n]])

    ranks, ent, mass = np.zeros(n, dtype=np.int64), np.zeros(n), np.zeros(n)
    order = sorted(range(n), key=lambda i: len(prompts[i]))  # batch similar lengths to reduce padding
    t0 = time.time()
    for s in range(0, n, a.batch_size):
        idx = order[s : s + a.batch_size]
        lp = score(model, trie, [prompts[i] for i in idx], tok.eos_token_id, device).double().cpu()
        tgt = lp.gather(1, target[idx][:, None])
        ranks[idx] = ((lp > tgt).sum(1) + 1).numpy()
        q = lp.log_softmax(-1)
        ent[idx] = -(q.exp() * q).sum(-1).numpy()
        mass[idx] = lp.logsumexp(-1).exp().numpy()
        if (s // a.batch_size) % 100 == 0:
            print(f"{s + len(idx)}/{n}  {time.time() - t0:.0f}s", flush=True)

    row = {"checkpoint": a.tag, "eval_split": a.split, "n": n, "beam_width": "exact"}
    row["NDCG@10"] = float(np.where(ranks <= 10, 1 / np.log2(ranks + 1), 0).mean())
    row.update({f"hit@{k}": float((ranks <= k).mean()) for k in KS})
    row["entropy_nats"] = float(ent.mean())
    row["valid_sid_mass"] = float(mass.mean())
    row["seconds"] = round(time.time() - t0, 1)
    assert math.isfinite(row["entropy_nats"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "eval.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    # Per-user results, for paired comparisons and bootstrap later
    np.savez_compressed(os.path.join(a.out, f"ranks_{a.tag}_{a.split}_{n}.npz"), rank=ranks, entropy=ent)
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
