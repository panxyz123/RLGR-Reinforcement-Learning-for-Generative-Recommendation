"""Wrapper around MiniOneRec rl.py: leaves upstream code untouched, adds logging, saves GPU memory, and pins sampling parameters.

Run from the MiniOneRec directory. Apart from the flags below, all arguments are passed to rl.train unchanged:
  --log_jsonl  output path, one JSON object per step
  --max_steps  stop early (the cosine learning-rate schedule scales with it); default -1
  --save_steps a fraction of total steps if below 1, otherwise a step count (1.0 saves every step); default 0.1
Single GPU only.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import fire
import torch
from transformers import GenerationConfig, TrainerCallback

import rl

FIELDS = {  # output field -> name in the Trainer logs
    "reward_mean": "reward",
    "reward_std": "reward_std",
    "frac_groups_zero_variance": "frac_groups_zero_variance",
    "kl_to_sft": "kl",
    "grad_norm": "grad_norm",
    "rollout_time": "rollout_time",
    "train_step_time": "train_step_time",
    "gpu_mem_peak": "gpu_mem_peak",
    "loss": "loss",
    "lr": "learning_rate",
    "diversity": "categorical_diversity",
}


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


class StepClock(TrainerCallback):
    def __init__(self, path):
        self.path = path
        self.rollout = self.step = 0.0

    def on_step_begin(self, args, state, control, **kw):
        self.rollout = 0.0
        self.t0 = now()

    def on_step_end(self, args, state, control, **kw):
        self.step = now() - self.t0

    def on_log(self, args, state, control, logs=None, **kw):
        if "loss" not in logs:  # summary row at the end of training
            return
        row = {"step": state.global_step}
        row.update({k: float(logs[v]) for k, v in FIELDS.items() if v in logs})
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")


def make_trainer(upstream, log_path):
    class LoggedTrainer(upstream):
        def __init__(self, *a, **kw):
            self.clock = StepClock(log_path)
            super().__init__(*a, **kw)
            assert self.accelerator.num_processes == 1, "run_grpo.py supports a single GPU only"
            self.add_callback(self.clock)
            # transformers>=4.50 overrides any parameter equal to its global default with the model's own
            # generation_config (temperature and repetition_penalty on Instruct models). Reset to neutral values.
            old = self.model.generation_config
            self.model.generation_config = GenerationConfig(
                bos_token_id=old.bos_token_id, eos_token_id=old.eos_token_id, pad_token_id=old.pad_token_id
            )
            generate = self.model.generate

            def timed(*ga, **gk):
                t = now()
                out = generate(*ga, **gk)
                self.clock.rollout += now() - t
                return out

            self.model.generate = timed

        def _prepare_inputs(self, inputs):
            out = super()._prepare_inputs(inputs)
            # The advantage is exactly 0 when all rewards in a group are equal
            adv = out["advantages"].view(-1, self.num_generations)
            self._metrics["frac_groups_zero_variance"].append((adv == 0).all(dim=1).float().mean().item())
            return out

        def log(self, logs, start_time=None):
            if "loss" in logs:
                c = self.clock
                self._metrics["rollout_time"].append(c.rollout)
                self._metrics["train_step_time"].append(c.step - c.rollout)
                peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                self._metrics["gpu_mem_peak"].append(peak)
            super().log(logs, start_time)

    return LoggedTrainer


class DeviceOnly:
    """rl.py loads an extra copy of the model, but rule/ranking rewards only use its .device. Skip that memory."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def from_pretrained(cls, *a, **kw):
        return cls()


def main(log_jsonl, max_steps=-1, save_steps=0.1, optim=None, **kw):
    assert kw.get("reward_type", "rule") in {"rule", "ranking", "ranking_only"}
    assert kw.get("sync_ref_model", False) is False, "the reference model must stay fixed at SFT, or kl_to_sft is meaningless"
    log_jsonl = os.path.abspath(log_jsonl)
    os.makedirs(os.path.dirname(log_jsonl), exist_ok=True)
    open(log_jsonl, "w").close()

    upstream_config = rl.GRPOConfig

    def config(**c):
        # No eval during training (each one runs rollouts on 4,866 valid rows); checkpoints are evaluated offline.
        c.update(eval_strategy="no", save_only_model=True, save_steps=save_steps, max_steps=max_steps)
        if optim:
            c["optim"] = optim
        return upstream_config(**c)

    rl.GRPOConfig = config
    rl.ReReTrainer = make_trainer(rl.ReReTrainer, log_jsonl)
    rl.AutoModelForCausalLM = DeviceOnly
    rl.train(**kw)


if __name__ == "__main__":
    fire.Fire(main)
