"""Save the top-K items that a checkpoint recommends, to study what it exposes and what GRPO would penalize.

Usage: python eval/dump_topk.py --ckpt ckpt/sft_full --tag sft_full [--split test] [--limit 0] [--k 500]
Writes results/dumps/topk_<tag>_<split>_<n>.npz: items (n, K) as row numbers of the unique SIDs, best first; target (n,).
With --split train, rows are a fixed random sample and the top 16 approximate a GRPO rollout, which samples its beams.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.eval_exact import Trie, score  # noqa: E402
from rlgr_paths import DUMPS, REPO, output  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from data import EvalSidDataset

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
    pick = np.random.default_rng(0).permutation(len(ds))[:n] if a.split == "train" else np.arange(n)
    prompts = [ds[int(i)]["input_ids"] for i in pick]
    target = np.array([trie.row[str(ds.data["item_sid"].iloc[int(i)]).strip()] for i in pick], dtype=np.int16)

    items = np.zeros((n, a.k), dtype=np.int16)
    order = sorted(range(n), key=lambda i: len(prompts[i]))
    t0 = time.time()
    for s in range(0, n, a.batch_size):
        idx = order[s : s + a.batch_size]
        items[idx] = score(model, trie, [prompts[i] for i in idx], tok.eos_token_id, device).topk(a.k).indices.cpu().numpy()
        if (s // a.batch_size) % 100 == 0:
            print(f"{s + len(idx)}/{n}  {time.time() - t0:.0f}s", flush=True)
    path = output(DUMPS, f"topk_{a.tag}_{a.split}_{n}.npz")
    np.savez_compressed(path, items=items, target=target, row=pick, sids=np.array(list(trie.row)))
    print(f"hit@16 {(items[:, :16] == target[:, None]).any(1).mean():.4f}  saved {path}")


if __name__ == "__main__":
    main()
