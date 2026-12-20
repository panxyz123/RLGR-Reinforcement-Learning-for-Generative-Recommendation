"""Shared pieces of the serving baselines (bench_hf.py, bench_vllm.py): prompts, timing summary, result rows."""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "serve"))
from bench_gr import load_prompts  # noqa: E402

NAME = "Office_Products_5_2016-10-2018-11"


def sid_strings(repo):
    """Catalogue SIDs in the order of the info file, as eval_exact.py reads them."""
    with open(os.path.join(repo, "data", "Amazon", "info", NAME + ".txt")) as f:
        return list(dict.fromkeys(line.split("\t")[0].strip() for line in f))


def save(row):
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "serve.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def latency_row(engine, tag, beam, times, hits):
    times = sorted(times)
    return {"mode": "baseline_latency", "engine": engine, "tag": tag, "beam_width": beam, "requests": len(times),
            "p50_ms": 1000 * statistics.median(times), "p95_ms": 1000 * times[int(0.95 * (len(times) - 1))],
            "target_in_beam": hits}


def throughput_row(engine, tag, beam, batch, n, seconds, note=None):
    row = {"mode": "baseline_throughput", "engine": engine, "tag": tag, "beam_width": beam, "batch": batch,
           "requests": n, "seconds": seconds, "requests_per_s": n / seconds if seconds else None}
    if note:
        row["note"] = note
    return row
