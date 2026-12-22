"""Numbers read from the training logs: drift, step time, who gets the learning signal, and what the reward curve tracks.

CPU only. Uses results/runs/*.jsonl (one row per step), results/eval/eval.jsonl, results/eval/tasks.jsonl and the
SFT and GRPO top lists on 2,000 training sequences.
Usage: python analysis/analyze_run_logs.py [--repo <MiniOneRec>]
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_exposure import dump  # noqa: E402
from rlgr_paths import EVAL, REPO, RUNS  # noqa: E402

FULL = ["grpo_base", "grpo_base_seed1", "grpo_miss05", "grpo_main_only", "grpo_pop05"]
NAME = "Office_Products_5_2016-10-2018-11"
TITLE_HISTORY = 10_000  # next-item prompts with title histories, sampled by rl.py


def read(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    logs = {r: read(os.path.join(RUNS, f"{r}.jsonl")) for r in FULL}
    col = lambda run, k: np.array([x[k] for x in logs[run]])  # noqa: E731

    print("1. Drift: KL to SFT on sampled tokens")
    for run in FULL:
        kl, step = col(run, "kl_to_sft"), col(run, "step")
        near = kl[(step > 865 - 100) & (step <= 865 + 100)].mean()
        print(f"  {run:16} {len(kl)} steps  mean over steps 766 to 965: {near:.1f}  over the last 200 steps: {kl[-200:].mean():.1f}")
    print("  valid SID mass on test: " + ", ".join(
        f"{r['checkpoint']} {r['valid_sid_mass']:.2f}" for r in read(os.path.join(EVAL, "eval.jsonl"))
        if r["eval_split"] == "test" and r["checkpoint"] in ("sft_full", "grpo_base_s1728", "grpo_base_seed1_s1728", "grpo_main_only_s1217")))

    print("\n2. Step time")
    for run in FULL:
        ro, up = col(run, "rollout_time"), col(run, "train_step_time")
        print(f"  {run:16} mean {np.mean(ro + up):.2f} s, median {np.median(ro + up):.2f} s; median rollout {np.median(ro):.2f} s, "
              f"update {np.median(up):.2f} s; rollout share {ro.sum() / (ro + up).sum():.1%}; peak memory {col(run, 'gpu_mem_peak').max():.1f} GiB")
    with open(os.path.join(RUNS, "bench_old_a5000.log")) as f:
        old, share = map(float, re.search(r"sec/step ([\d.]+)\s+rollout share ([\d.]+)%", f.read()).groups())
    bench = read(os.path.join(RUNS, "grpo_base_bench_tb256.jsonl"))[2:]  # without two warm-up steps, as in summarize_grpo.py
    roll, upd = np.mean([x["rollout_time"] for x in bench]), np.mean([x["train_step_time"] for x in bench])
    print(f"  benchmark on one RTX A5000: upstream code {old:.2f} s per step (update {old * (1 - share / 100):.1f} s), "
          f"this repo {roll + upd:.2f} s (update {upd:.1f} s): {100 * (1 - (roll + upd) / old):.0f}% less")

    print("\n3. Popularity of the targets that carry a learning signal (next-item groups, logged by the POP run)")
    names = ("rare", "mid", "popular")
    for what, label in (("groups", "all groups"), ("signal", "groups with a hit"), ("signal_w", "the same, weighted (POP=0.5)")):
        v = np.array([col("grpo_pop05", f"{what}_{n}").sum() for n in names])
        print(f"  {label:30} " + " / ".join(f"{n} {x:.0f}%" for n, x in zip(names, 100 * v / v.sum())))

    print("\n4. What the training reward tracks")
    base, run = dump("sft_full", "train"), dump("grpo_base", "train")
    assert (base["row"] == run["row"]).all()
    d = [100.0 * (z["items"][:, :16] == z["target"][:, None]).any(1) for z in (base, run)]
    e = d[1] - d[0]
    print(f"  next-item task, {len(e)} training sequences, hit@16 of grpo_base vs SFT: {e.mean():+.1f} ±{1.96 * e.std(ddof=1) / len(e) ** 0.5:.1f}")
    ev = {(r["checkpoint"], r["eval_split"]): r["hit@16"] for r in read(os.path.join(EVAL, "eval.jsonl"))}
    print(f"  next-item task, test, hit@16: {100 * (ev['grpo_base_s1728', 'test'] - ev['sft_full', 'test']):+.1f}")
    with open(os.path.join(RUNS, "grpo_base.log"), errors="replace") as f:
        total = int(re.search(r"num_rows: (\d+)", f.read())[1])
    with open(os.path.join(a.repo, "data", "Amazon", "train", NAME + ".csv"), newline="") as f:
        main_n = sum(1 for _ in csv.DictReader(f))
    n = {"next item, SID history": main_n, "item text to SID": total - main_n - TITLE_HISTORY, "next item, title history": TITLE_HISTORY}
    print(f"  {total} RL prompts per epoch: " + ", ".join(f"{k} {v} ({v / total:.1%})" for k, v in n.items()))
    tasks = {(r["checkpoint"], r["task"]): r for r in read(os.path.join(EVAL, "tasks.jsonl"))}
    for tag in ("grpo_base", "grpo_base_seed1"):
        gain = {t: 100 * (tasks[tag, t]["hit@16"] - r["hit@16"]) for (c, t), r in tasks.items() if c == "sft_full"}
        size = [tasks["sft_full", t]["n"] for t in ("item_title_to_sid", "item_description_to_sid")]
        text = np.average([gain["item_title_to_sid"], gain["item_description_to_sid"]], weights=size)
        parts = [gain["next_item_sid_history"], text, gain["next_item_title_history"]]
        hits = 1 - col(tag, "frac_groups_zero_variance")
        rise = 100 * (hits[-171:].mean() - hits[:173].mean())  # last and first interval between checkpoints
        print(f"  {tag}: hit@16 change by prompt type {', '.join(f'{x:+.1f}' for x in parts)}; weighted by share "
              f"{np.average(parts, weights=list(n.values())):+.1f}; rise of groups with a hit in the training log {rise:+.1f}")


if __name__ == "__main__":
    main()
