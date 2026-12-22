"""Exact hit rates of a checkpoint on each kind of RL training prompt, to see which tasks the reward gains come from.

Usage: python eval/eval_tasks.py --ckpt ckpt/sft_full --tag sft_full [--limit 500]
Builds the prompts exactly as MiniOneRec rl.py does: the next-item task with SID histories (SidDataset), item title or
description to SID (RLTitle2SidDataset), and the next-item task with title histories (RLSeqTitle2SidDataset). A fixed
sample of each is scored over the full catalogue. Appends rows to results/eval/tasks.jsonl.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.eval_exact import Trie, score  # noqa: E402
from rlgr_paths import EVAL, REPO, output  # noqa: E402

KS = [1, 10, 16, 100, 500]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=500, help="prompts per task")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from data import RLSeqTitle2SidDataset, RLTitle2SidDataset, SidDataset

    name = "Office_Products_5_2016-10-2018-11"
    base = os.path.join(a.repo, "data", "Amazon")
    train = os.path.join(base, "train", name + ".csv")
    index = os.path.join(base, "index", "Office_Products")
    category = "office products"
    random.seed(0)
    sets = {
        "next_item_sid_history": SidDataset(train, category=category, sample=-1),
        "item_text_to_sid": RLTitle2SidDataset(item_file=index + ".item.json", index_file=index + ".index.json", category=category),
        "next_item_title_history": RLSeqTitle2SidDataset(train, category=category, sample=-1),
    }
    pairs = {}
    for task, ds in sets.items():
        rows = [ds[i] for i in random.Random(0).sample(range(len(ds)), min(a.limit, len(ds)))]
        if task == "item_text_to_sid":  # two prompt templates; report them separately
            for sub, key in (("item_title_to_sid", "Which item has the title"), ("item_description_to_sid", "An item can be described")):
                pairs[sub] = [(r["prompt"], r["completion"]) for r in rows if key in r["prompt"]]
        else:
            pairs[task] = [(r["prompt"], r["completion"]) for r in rows]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    trie = Trie(tok, os.path.join(base, "info", name + ".txt"))
    out = output(EVAL, "tasks.jsonl")
    for task, items in pairs.items():
        prompts = [tok(p, add_special_tokens=False).input_ids for p, _ in items]  # as the GRPO trainer tokenizes them
        target = torch.tensor([trie.row[c.strip().strip('"')] for _, c in items])
        ranks = np.zeros(len(items), dtype=np.int64)
        t0 = time.time()
        for s in range(0, len(items), a.batch_size):
            idx = list(range(s, min(s + a.batch_size, len(items))))
            lp = score(model, trie, [prompts[i] for i in idx], tok.eos_token_id, device).float().cpu()
            ranks[idx] = ((lp > lp.gather(1, target[idx][:, None])).sum(1) + 1).numpy()
        row = {"checkpoint": a.tag, "task": task, "n": len(items), **{f"hit@{k}": float((ranks <= k).mean()) for k in KS}}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
