"""Save the full item distribution of a checkpoint for a sample of sequences, to see where probability mass moves.

Usage: python eval/dump_logp.py --ckpt ckpt/sft_full --tag sft_full [--split test] [--limit 1000]
Writes results/dumps/logp_<tag>_<split>_<n>.npz: logp (n, items) in float16, over all SIDs and unnormalized (the
unconstrained model may also put mass on invalid SIDs), plus target and the row numbers used. Rows are the first n of
the split, the same for every checkpoint.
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
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--limit", type=int, default=1000)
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
    n = min(a.limit, len(ds))
    prompts = [ds[i]["input_ids"] for i in range(n)]
    target = np.array([trie.row[str(s).strip()] for s in ds.data["item_sid"].iloc[:n]], dtype=np.int16)
    out = np.zeros((n, len(trie.row)), dtype=np.float16)
    t0 = time.time()
    for s in range(0, n, a.batch_size):
        idx = list(range(s, min(s + a.batch_size, n)))
        out[idx] = score(model, trie, [prompts[i] for i in idx], tok.eos_token_id, device).float().cpu().numpy()
        if (s // a.batch_size) % 50 == 0:
            print(f"{idx[-1] + 1}/{n}  {time.time() - t0:.0f}s", flush=True)
    path = output(DUMPS, f"logp_{a.tag}_{a.split}_{n}.npz")
    np.savez_compressed(path, logp=out, target=target, sids=np.array(list(trie.row)))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
