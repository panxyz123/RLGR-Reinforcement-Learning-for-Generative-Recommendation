"""Rollout cost on SGLang, as a feasibility check for moving GRPO rollouts off transformers `generate` (P4-06).

One GRPO step generates 16 candidates for each of 32 prompts. This sends the same shape to a running SGLang server (one
request per prompt, beam width 16, 3 tokens, catalogue trie) and times the batch, then times a weight reload, which a
training loop would need after every update. Compare with `rollout_time` of a BENCH run of scripts/s4_grpo.sh on the
same GPU (transformers beam sampling inside the trainer).

Not equivalent to the trainer's rollout: MiniOneRec samples within beam search (do_sample=True with num_beams=16), while
SGLang's beam search is deterministic, and the prompts here are test prompts of the next-item task only. Treat the result
as the engine's cost for this shape, not as a drop-in replacement.

Usage (server started by serve/start_server.sh): python train/bench_rollout.py --ckpt /tmp/rlgr/serve_ckpt/grpo_base
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import time

import aiohttp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "serve"))
from bench_gr import load_prompts, post  # noqa: E402


async def one_step(session, url, prompts, group):
    t = time.perf_counter()
    outs = await asyncio.gather(*(post(session, url + "/generate", {
        "input_ids": p, "sampling_params": {"beam_width": group, "n": group, "max_new_tokens": 3}}) for p in prompts))
    assert all(ok for _, ok, _ in outs), [o for o, ok, _ in outs if not ok][:1]
    return time.perf_counter() - t


async def run(a, prompts):
    rows = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
        await one_step(s, a.url, prompts[: a.prompts], a.group)  # warm-up
        steps = [await one_step(s, a.url, prompts[i * a.prompts:(i + 1) * a.prompts], a.group) for i in range(a.steps)]
        rows["rollout_s"] = steps
        syncs = []
        for _ in range(a.syncs):
            t = time.perf_counter()
            out, ok, _ = await post(s, a.url + "/update_weights_from_disk", {"model_path": a.ckpt})
            assert ok and out.get("success", True), out
            syncs.append(time.perf_counter() - t)
        rows["weight_sync_s"] = syncs
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="converted checkpoint the server runs; also reloaded to time a sync")
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--repo", default=os.path.join(ROOT, "third_party", "MiniOneRec"))
    ap.add_argument("--prompts", type=int, default=32, help="prompts per GRPO step")
    ap.add_argument("--group", type=int, default=16, help="candidates per prompt")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--syncs", type=int, default=3)
    a = ap.parse_args()

    prompts, _, _ = load_prompts(a.ckpt, a.repo, "test", a.prompts * (a.steps + 1))
    r = asyncio.run(run(a, prompts))
    row = {"mode": "rollout", "prompts": a.prompts, "group": a.group, "steps": a.steps,
           "rollout_median_s": statistics.median(r["rollout_s"]), "rollout_s": r["rollout_s"],
           "weight_sync_median_s": statistics.median(r["weight_sync_s"]), "weight_sync_s": r["weight_sync_s"]}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "rollout_bench.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in row.items() if not k.endswith("_s") or "median" in k}))


if __name__ == "__main__":
    main()
