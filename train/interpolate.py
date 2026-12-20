"""Weight interpolation between the SFT and GRPO checkpoints (P3-03): theta = (1 - a) * SFT + a * GRPO.

A no-training way to trade GRPO's head gain against SFT's recall in a single model (as in WiSE-FT and model soups), so
serving cost stays that of one model. Interpolates in float32 and saves bfloat16, the format the checkpoints use.

Usage: python train/interpolate.py --sft ckpt/sft_full --grpo ckpt/grpo_base --alphas 0.25 0.5 0.75 --out /tmp/rlgr/interp
Writes <out>/<grpo name>_a<alpha>, then evaluate each with eval_exact.py.
"""
import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--grpo", required=True)
    ap.add_argument("--alphas", type=float, nargs="+", required=True, help="weight of GRPO, 0 = SFT, 1 = GRPO")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0, t1 = AutoTokenizer.from_pretrained(a.sft), AutoTokenizer.from_pretrained(a.grpo)
    assert t0.get_vocab() == t1.get_vocab(), "the two checkpoints use different vocabularies"
    sft = AutoModelForCausalLM.from_pretrained(a.sft, dtype=torch.float32).state_dict()
    grpo_model = AutoModelForCausalLM.from_pretrained(a.grpo, dtype=torch.float32)
    grpo = {k: v.clone() for k, v in grpo_model.state_dict().items()}
    assert sft.keys() == grpo.keys() and all(sft[k].shape == grpo[k].shape for k in sft), "architectures differ"

    for alpha in a.alphas:
        dst = os.path.join(a.out, f"{os.path.basename(os.path.normpath(a.grpo))}_a{alpha:g}")
        assert not os.path.exists(dst), f"{dst} exists"
        with torch.no_grad():
            for k, p in grpo_model.state_dict().items():
                p.copy_((1 - alpha) * sft[k] + alpha * grpo[k])
        grpo_model.to(torch.bfloat16).save_pretrained(dst)
        grpo_model.to(torch.float32)
        t1.save_pretrained(dst)
        print(f"alpha {alpha:g} -> {dst}", flush=True)


if __name__ == "__main__":
    main()
