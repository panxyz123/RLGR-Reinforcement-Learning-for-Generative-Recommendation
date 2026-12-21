"""How much of a GRPO rollout is spent in MiniOneRec's ConstrainedLogitsProcessor (P4).

Generates one rollout-shaped batch (32 prompts x 16 sampled beams, 3 SID tokens) with transformers, as the trainer does,
and times the logits processor separately from the whole generate call. Training venv, original checkpoint.

Usage: python train/profile_rollout.py --ckpt ckpt/sft_full
"""
import argparse
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "serve"))
from bench_baselines_common import load_prompts, sid_strings  # noqa: E402
from bench_hf import build_constraint  # noqa: E402


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--repo", default=os.path.join(ROOT, "third_party", "MiniOneRec"))
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--group", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()

    sys.path.insert(0, a.repo)
    from LogitProcessor import ConstrainedLogitsProcessor

    spent = [0.0]
    call = ConstrainedLogitsProcessor.__call__

    def timed(self, input_ids, scores):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = call(self, input_ids, scores)
        torch.cuda.synchronize()
        spent[0] += time.perf_counter() - t
        return out

    ConstrainedLogitsProcessor.__call__ = timed

    tok = AutoTokenizer.from_pretrained(a.ckpt)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16).cuda().eval()
    allowed = build_constraint(tok, sid_strings(a.repo))
    prompts, _, _ = load_prompts(a.ckpt, a.repo, "test", a.prompts * (a.repeats + 1))

    def rollout(batch):
        L = max(map(len, batch))
        ids = torch.tensor([[pad] * (L - len(p)) + p for p in batch], device="cuda")
        mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in batch], device="cuda")
        clp = ConstrainedLogitsProcessor(prefix_allowed_tokens_fn=allowed, num_beams=a.group, base_model="qwen",
                                         eos_token_id=tok.eos_token_id)
        model.generate(ids, attention_mask=mask, num_beams=a.group, num_return_sequences=a.group, max_new_tokens=3,
                       do_sample=True, temperature=1.0, top_k=None, top_p=None, logits_processor=LogitsProcessorList([clp]),
                       pad_token_id=pad, eos_token_id=tok.eos_token_id)
        torch.cuda.synchronize()

    rollout(prompts[: a.prompts])  # warm-up
    total, spent[0] = 0.0, 0.0
    for r in range(1, a.repeats + 1):
        t = time.perf_counter()
        rollout(prompts[r * a.prompts:(r + 1) * a.prompts])
        total += time.perf_counter() - t
    print(f"rollout {total / a.repeats:.3f} s per step; logits processor {spent[0] / a.repeats:.3f} s "
          f"({100 * spent[0] / total:.0f}%)")


if __name__ == "__main__":
    main()
