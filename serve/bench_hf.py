"""Baseline for serve/README.md: the same retrieval with transformers `generate`, as MiniOneRec's evaluate.py does it
(constrained beam search through ConstrainedLogitsProcessor over the full vocabulary, no shared prompt KV).

Runs in the training venv on the original (unconverted) checkpoint. Two measurements per beam width:
  latency     one request at a time, p50 and p95 over --n requests
  throughput  batches of --batches requests, requests per second; stops at the first out-of-memory batch size
Generation stops after the three SID tokens, as in the SGLang runs. Results go to results/serve/serve.jsonl.

Usage: python serve/bench_hf.py --ckpt ckpt/sft_full --tag sft --beams 256 500
"""
import argparse
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlgr_paths import REPO  # noqa: E402
from serve.bench_baselines_common import latency_row, load_prompts, save, sid_strings, throughput_row  # noqa: E402

PREFIX_INDEX = 3  # MiniOneRec keys the first step on the last 3 prompt tokens ("### Response:\n")


def build_constraint(tok, sids):
    """MiniOneRec's prefix table: allowed next tokens keyed by the generated prefix (evaluate.py, semantic IDs)."""
    assert len(tok("### Response:\n").input_ids) == PREFIX_INDEX, "the response header no longer spans PREFIX_INDEX tokens"
    table = {}
    for s in sids:
        ids = tok(f"### Response:\n{s}\n").input_ids + [tok.eos_token_id]
        for i in range(PREFIX_INDEX, len(ids)):
            key = "-".join(map(str, ids[:i] if i == PREFIX_INDEX else ids[PREFIX_INDEX:i]))
            table.setdefault(key, set()).add(ids[i])
    table = {k: list(v) for k, v in table.items()}
    return lambda batch_id, ids: table.get("-".join(map(str, ids)), [])


def make_generate(model, tok, allowed, repo):
    sys.path.insert(0, repo)
    from LogitProcessor import ConstrainedLogitsProcessor

    def generate(prompts, beam):
        L = max(map(len, prompts))
        ids = torch.tensor([[tok.pad_token_id] * (L - len(p)) + p for p in prompts], device=model.device)
        mask = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in prompts], device=model.device)
        clp = ConstrainedLogitsProcessor(prefix_allowed_tokens_fn=allowed, num_beams=beam, base_model="qwen",
                                         eos_token_id=tok.eos_token_id)
        out = model.generate(ids, attention_mask=mask, num_beams=beam, num_return_sequences=beam, max_new_tokens=3,
                             do_sample=False, top_k=None, top_p=None, temperature=None, length_penalty=0.0,
                             logits_processor=LogitsProcessorList([clp]), pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return out[:, L:].view(len(prompts), beam, -1)

    return generate


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="original checkpoint (not the SGLang conversion)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--beams", type=int, nargs="+", default=[256, 500])
    ap.add_argument("--n", type=int, default=50, help="requests for the latency measurement")
    ap.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8, 16])
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.ckpt)
    tok.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.ckpt, dtype=torch.bfloat16).to(device).eval()
    prompts, target, sid_row = load_prompts(a.ckpt, a.repo, "test", a.n + max(a.batches) * 2)
    generate = make_generate(model, tok, build_constraint(tok, sid_strings(a.repo)), a.repo)
    engine = "transformers"
    for beam in a.beams:
        generate(prompts[:1], beam)  # warm-up
        times, hits = [], 0
        for i in range(a.n):
            t = time.perf_counter()
            out = generate([prompts[i]], beam)
            times.append(time.perf_counter() - t)
            rows = {sid_row.get(tuple(x), -1) for x in out[0].tolist()}
            hits += int(target[i]) in rows
        save(latency_row(engine, a.tag, beam, times, hits))
        for bs in a.batches:
            batch = prompts[a.n:a.n + bs]
            try:
                generate(batch, beam)
                t = time.perf_counter()
                generate(batch, beam)
                save(throughput_row(engine, a.tag, beam, bs, bs, time.perf_counter() - t))
            except (torch.OutOfMemoryError, RuntimeError) as e:
                # On MIG slices an allocation failure can surface as an NVML assert instead of OutOfMemoryError
                if not isinstance(e, torch.OutOfMemoryError) and "NVML" not in str(e):
                    raise
                torch.cuda.empty_cache()
                save(throughput_row(engine, a.tag, beam, bs, bs, None, note="out of memory"))
                break


if __name__ == "__main__":
    main()
