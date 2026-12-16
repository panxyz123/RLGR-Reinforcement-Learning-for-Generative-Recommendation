"""MiniOneRec rl.py 的包装：不改上游代码，补日志、省显存、防采样参数被覆盖。

在 MiniOneRec 目录下运行。除下面几个参数外，其余原样传给 rl.train：
  --log_jsonl  每步一行 JSON
  --max_steps  提前结束（cosine 学习率会按它缩放），默认 -1
  --save_steps 小于 1 为总步数的比例，大于等于 1 为步数（1.0 会每步都存），默认 0.1
仅支持单卡。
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

FIELDS = {  # 输出字段 -> Trainer 日志里的名字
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
        if "loss" not in logs:  # 训练结束时的汇总行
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
            assert self.accelerator.num_processes == 1, "run_grpo.py 只支持单卡"
            self.add_callback(self.clock)
            # transformers>=4.50 会用模型自带的 generation_config 覆盖等于全局默认值的参数
            # （Instruct 版的 temperature、repetition_penalty），这里清成中性值。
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
            # 组内 reward 全同时 advantage 精确为 0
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
    """rl.py 会额外加载一份模型，但 rule/ranking 奖励只用到它的 .device；省掉这份显存。"""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def from_pretrained(cls, *a, **kw):
        return cls()


def main(log_jsonl, max_steps=-1, save_steps=0.1, optim=None, **kw):
    assert kw.get("reward_type", "rule") in {"rule", "ranking", "ranking_only"}
    assert kw.get("sync_ref_model", False) is False, "参考模型必须固定为 SFT，否则 kl_to_sft 没有意义"
    log_jsonl = os.path.abspath(log_jsonl)
    os.makedirs(os.path.dirname(log_jsonl), exist_ok=True)
    open(log_jsonl, "w").close()

    upstream_config = rl.GRPOConfig

    def config(**c):
        # 训练中不跑 eval（每次要对 4,866 条 valid 做 rollout），改为离线评估 checkpoint。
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
