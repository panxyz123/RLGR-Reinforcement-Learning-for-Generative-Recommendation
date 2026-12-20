"""Client for SGLang's native beam search on an RLGR checkpoint converted by convert_for_sglang.py.

Modes:
  probe    send one request and print the raw response, to check the response format first
  quality  beam hit@K and NDCG@10 on the first --n test sequences, and agreement with exact full-catalogue ranks
           (eval_exact.py) of the same model: does the beam keep the target exactly when the exact rank is within K?
  load     open-loop Poisson arrivals at each --qps for --duration seconds; latency percentiles and completion rate;
           capacity = highest QPS whose p95 latency is within each --slo_ms and at least 98% of requests complete

Prompts are the evaluation prompts of eval_exact.py, sent as token ids. Results are appended to results/serve.jsonl.
"""
import argparse
import asyncio
import json
import os
import sys
import time

import aiohttp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eval_exact import Trie  # noqa: E402

NAME = "Office_Products_5_2016-10-2018-11"


def load_prompts(ckpt, repo, split, n):
    from transformers import AutoTokenizer
    sys.path.insert(0, repo)
    from data import EvalSidDataset
    base = os.path.join(repo, "data", "Amazon")
    tok = AutoTokenizer.from_pretrained(ckpt)
    trie = Trie(tok, os.path.join(base, "info", NAME + ".txt"))
    ds = EvalSidDataset(train_file=os.path.join(base, split, NAME + ".csv"), tokenizer=tok, max_len=2560,
                        category="office products", test=True, K=0, seed=42)
    n = min(n or len(ds), len(ds))
    prompts = [list(map(int, ds[i]["input_ids"])) for i in range(n)]
    target = np.array([trie.row[str(s).strip()] for s in ds.data["item_sid"].iloc[:n]])
    sid_row = {tuple(map(int, tok.encode(s, add_special_tokens=False))): r for s, r in trie.row.items()}
    return prompts, target, sid_row


def save(rows):
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "serve.jsonl"), "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            print(json.dumps(r), flush=True)


def body(ids, beam):
    return {"input_ids": ids, "sampling_params": {"beam_width": beam, "n": beam, "max_new_tokens": 3}}


def ranked_rows(resp, sid_row):
    """Item rows in the order the server returned them (best first), from meta_info.beam_results."""
    beams = resp["meta_info"]["beam_results"]
    beams = sorted(beams, key=lambda b: -b["meta_info"]["sequence_score"]) if "meta_info" in beams[0] else beams
    return [sid_row.get(tuple(b["output_ids"][:3]), -1) for b in beams]


async def post(session, url, payload):
    t = time.perf_counter()
    async with session.post(url, json=payload) as r:
        out = await r.json()
        ok = r.status == 200
    return out, ok, time.perf_counter() - t


async def quality(a, prompts, target, sid_row):
    sem = asyncio.Semaphore(a.concurrency)
    found = np.full(len(prompts), 10**9)

    async def one(i, s):
        async with sem:
            out, ok, _ = await post(s, a.url + "/generate", body(prompts[i], a.beam))
            assert ok, out
            rows = ranked_rows(out, sid_row)
            if target[i] in rows:
                found[i] = rows.index(target[i]) + 1

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
        await asyncio.gather(*(one(i, s) for i in range(len(prompts))))
    row = {"mode": "quality", "tag": a.tag, "beam_width": a.beam, "n": len(prompts),
           "NDCG@10": float(np.where(found <= 10, 1 / np.log2(found + 1), 0).mean())}
    ks = sorted({k for k in (10, 50, 100, 200, 500) if k <= a.beam} | {a.beam})  # hit@beam: target anywhere in the beam
    row.update({f"hit@{k}": float((found <= k).mean()) for k in ks})
    if a.exact:
        exact = np.load(a.exact)["rank"][: len(prompts)]
        for k in ks:
            e, b = exact <= k, found <= k
            row[f"exact_hit@{k}"] = float(e.mean())
            row[f"lost@{k}"] = float((e & ~b).mean())  # target in the exact top K, but not in the beam top K
            row[f"agree@{k}"] = float((e == b).mean())
    return row


async def load(a, prompts):
    rng = np.random.default_rng(0)
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=a.timeout)) as s:
        await post(s, a.url + "/generate", body(prompts[0], a.beam))  # warm-up
        for qps in a.qps:
            lat, ok, tasks = [], [], []

            async def one(ids):
                try:
                    _, good, dt = await post(s, a.url + "/generate", body(ids, a.beam))
                except Exception:
                    good, dt = False, a.timeout
                ok.append(good)
                lat.append(dt)

            t_end, t = time.perf_counter() + a.duration, time.perf_counter()
            i = 0
            while t < t_end:
                tasks.append(asyncio.create_task(one(prompts[i % len(prompts)])))
                i += 1
                t += rng.exponential(1 / qps)
                await asyncio.sleep(max(0.0, t - time.perf_counter()))
            await asyncio.gather(*tasks)
            lat_ok = np.array([l for l, g in zip(lat, ok) if g]) * 1000
            row = {"mode": "load", "tag": a.tag, "beam_width": a.beam, "offered_qps": qps, "requests": len(ok),
                   "completed": float(np.mean(ok)), "achieved_qps": len(lat_ok) / a.duration,
                   **{f"p{q}_ms": float(np.percentile(lat_ok, q)) if len(lat_ok) else None for q in (50, 95, 99)}}
            save([row])  # written at once, so a later failure does not lose finished levels
            rows.append(row)
    caps = []
    for slo in a.slo_ms:
        good = [r["offered_qps"] for r in rows if r["completed"] >= 0.98 and r["p95_ms"] is not None and r["p95_ms"] <= slo]
        caps.append({"mode": "capacity", "tag": a.tag, "beam_width": a.beam, "slo_p95_ms": slo,
                     "max_qps": max(good) if good else 0.0})
    return caps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["probe", "quality", "load"])
    ap.add_argument("--ckpt", required=True, help="the converted checkpoint the server runs (for its tokenizer)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--repo", default=os.path.join(ROOT, "third_party", "MiniOneRec"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--beam", type=int, default=256)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--exact", default=None, help="ranks_<tag>_test_4866.npz of the same model from eval_exact.py")
    ap.add_argument("--qps", type=float, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--timeout", type=float, default=30)
    ap.add_argument("--slo_ms", type=float, nargs="+", default=[100, 300])
    a = ap.parse_args()

    prompts, target, sid_row = load_prompts(a.ckpt, a.repo, a.split, a.n)
    if a.mode == "probe":
        import urllib.request
        req = urllib.request.Request(a.url + "/generate", data=json.dumps(body(prompts[0], min(a.beam, 8))).encode(),
                                     headers={"Content-Type": "application/json"})
        out = json.load(urllib.request.urlopen(req))
        print(json.dumps(out, indent=1)[:3000])
        print("ranked item rows:", ranked_rows(out, sid_row), "target row:", int(target[0]))
        return
    rows = asyncio.run(quality(a, prompts, target, sid_row)) if a.mode == "quality" else asyncio.run(load(a, prompts))
    save(rows if isinstance(rows, list) else [rows])


if __name__ == "__main__":
    main()
