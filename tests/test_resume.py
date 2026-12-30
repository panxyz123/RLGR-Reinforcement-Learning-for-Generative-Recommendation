"""A GRPO run that is stopped and resumed ends with the same log and weights as an uninterrupted one, byte for byte.

Runs scripts/s4_grpo.sh logic on a tiny random model on the CPU, about 20 steps, with and without the anchor, and with corrected labels.
"""
import json
import os
import subprocess
import sys

import pytest
from helpers import HAS_UPSTREAM, INFO, NAME, REPO, ROOT, WHY, model, tokenizer

pytestmark = pytest.mark.skipif(not HAS_UPSTREAM, reason=WHY)
CPU_RUN = """
import runpy, sys
import transformers.training_args as ta
init = ta.TrainingArguments.__post_init__
def cpu(self):
    self.use_cpu = True
    init(self)
ta.TrainingArguments.__post_init__ = cpu
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def train(ckpt, out, *extra):
    data = os.path.join(REPO, "data", "Amazon")
    path = lambda split: os.path.join(data, split, NAME + ".csv")  # noqa: E731
    index = os.path.join(data, "index", "Office_Products.")
    cmd = [
        sys.executable, "-c", CPU_RUN, os.path.join(ROOT, "train", "run_grpo.py"), "--model_path", ckpt, "--sample", "200",
        "--train_batch_size", "256", "--gradient_accumulation_steps", "2", "--optim", "adamw_torch", "--num_generations", "16",
        "--beam_search", "True", "--reward_type", "ranking", "--sync_ref_model", "False", "--test_during_training", "False",
        "--learning_rate", "1e-5", "--beta", "1e-3", "--category", "Office_Products", "--train_file", path("train"),
        "--eval_file", path("valid"), "--info_file", INFO, "--sid_index_path", index + "index.json",
        "--item_meta_path", index + "item.json", "--output_dir", os.path.join(out, "out"), "--log_jsonl",
        os.path.join(out, "log.jsonl"), "--state_dir", os.path.join(out, "state"), "--save_steps", "0.5", *extra]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "WANDB_MODE": "disabled", "TOKENIZERS_PARALLELISM": "false"}
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    return p.stdout


def result(out):
    times = {"rollout_time", "train_step_time", "gpu_mem_peak"}
    with open(os.path.join(out, "log.jsonl")) as f:
        log = [{k: v for k, v in json.loads(x).items() if k not in times} for x in f]
    with open(os.path.join(out, "out", "final_checkpoint", "model.safetensors"), "rb") as f:
        return log, f.read()


@pytest.mark.parametrize("extra", [(), ("--anchor", "0.1"), ("--fix_labels", "own"), ("--fix_labels", "all"),
                                   ("--fix_labels", "own", "--rank_penalty", "False"), ("--fix_labels", "own", "--judge", "0.3"),
                                   ("--fix_labels", "own", "--sdpo", "True"),
                                   ("--fix_labels", "own", "--sdpo", "True", "--sdpo_negatives", "beam")],
                         ids=["grpo", "anchor", "own", "all", "no_rank", "judge", "sdpo", "sdpo_beam"])
def test_resume(tmp_path, extra):
    tok = tokenizer()
    ckpt = str(tmp_path / "ckpt")
    model(tok).save_pretrained(ckpt)
    tok.save_pretrained(ckpt)
    whole, parts = str(tmp_path / "whole"), str(tmp_path / "parts")
    train(ckpt, whole, *extra)
    train(ckpt, parts, *extra, "--stop_at", "7")
    train(ckpt, parts, *extra)
    (log, weights), (log2, weights2) = result(whole), result(parts)
    hits = sum(r.get("reward_std", r.get("sdpo_margin", 0)) != 0 for r in log)
    print(f"{len(log)} steps, {hits} with a reward signal")
    assert hits > 0, "without any reward the test would show nothing"
    assert log == log2 and weights == weights2
