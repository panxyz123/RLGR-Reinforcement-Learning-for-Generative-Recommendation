"""Wrapper around MiniOneRec rl.py: leaves upstream code untouched.

Adds per-step logging, processes each rollout group's shared prompt once, resumes across pods, evaluates every saved
checkpoint, and pins sampling parameters.

Run from the MiniOneRec directory. Apart from the flags below, all arguments are passed to rl.train unchanged:
  --log_jsonl  output path, one JSON object per step
  --max_steps  stop early (the cosine learning-rate schedule scales with it); default -1
  --save_steps a fraction of total steps if below 1, otherwise a step count (1.0 saves every step); default 0.1
  --optim      override the upstream optimizer name
  --state_dir  persistent directory (home); enables resuming and keeps the newest full checkpoint there
  --run_name, --eval_splits (e.g. valid,test), --eval_limit (rows, 0 for all)
               evaluate every saved checkpoint with eval_exact.py as <run_name>_s<step>
  --rollout_defaults instruct
               control experiment: let transformers apply the Qwen2.5-Instruct generation defaults to rollouts,
               as happens silently when training starts from an Instruct checkpoint
  --miss_weight  multiplies the negative advantages: 1 is standard GRPO, 0 keeps only the rewards for hits
  --main_task_only  train only on the next-item task with SID histories, without the two auxiliary title tasks
  --pop_alpha  popularity-debiased advantages: each next-item group is weighted by (c + 1)^-alpha, where c counts the
               target as a next item in the training file, normalized to mean 1 over the next-item prompts. The weight
               is applied after group normalization (a scaled hit reward would cancel there). Auxiliary prompts keep 1.
  --fix_labels corrected reward labels (train/labels.py). own: every row is rewarded against its own target; all: in
               addition, every next item seen after the same prompt in training counts as a hit
  --rank_penalty False  a miss gets 0 whatever its rank, instead of a larger penalty for more probable candidates;
               needs --fix_labels
  --judge      partial credit for misses that a frozen co-purchase table supports (train/judge.py): the largest credit,
               e.g. 0.3; 0 switches it off. Needs --fix_labels own
  --sdpo       replace GRPO by softmax DPO (train/sdpo.py): the row's own target against 15 random items, no rollouts;
               needs --fix_labels own. --sdpo_beta is its beta, default 1
  --sdpo_negatives  random, or beam: the 15 negatives are the policy's own rollouts, generated exactly as for GRPO
  --anchor     weight of the out-of-rollout anchor (train/anchor.py), 0.1 in the paper; 0 switches it off
  --anchor_scope  near (as in the paper) or mixed (half of the anchors from the whole catalogue)
  --stop_at    save, evaluate and stop after this step without changing the learning-rate schedule, unlike --max_steps;
               rerunning without it continues the same run
  --share_prompt False falls back to the upstream log-probability code
Single GPU only.
"""
import collections
import csv
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())  # the MiniOneRec directory

import fire
import torch
from transformers import GenerationConfig, Trainer, TrainerCallback
from trl.trainer.utils import selective_log_softmax

import rl
from rlgr_paths import EVAL, ROOT
from train.anchor import Anchors, anchor_kl
from train.ckpt_state import Persist, restore, step_of
from train.judge import Judge
from train.labels import COLUMN, Answers
from train.sdpo import Pairs, sdpo_loss

# https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/generation_config.json
MODEL_DEFAULTS = {
    None: {},
    "instruct": dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1),
}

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
    "pop_weight_mean": "pop_weight_mean",
    "anchor_kl": "anchor_kl",
    "judge_groups_hit": "judge_groups_hit",
    "judge_groups_credit_only": "judge_groups_credit_only",
    "judge_credit_mean": "judge_credit_mean",
    "sdpo_win": "sdpo_win",
    "sdpo_margin": "sdpo_margin",
    "sdpo_beam_has_target": "sdpo_beam_has_target",
    "sdpo_random_fill": "sdpo_random_fill",
    **{f"{k}_{g}": f"{k}_{g}" for k in ("groups", "signal", "signal_w") for g in ("rare", "mid", "popular")},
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


class Evaluate(TrainerCallback):
    """Run eval_exact.py on each saved checkpoint while training waits, so only metrics need to be kept."""

    def __init__(self, run_name, splits, limit):
        self.run_name, self.splits, self.limit = run_name, splits, limit
        self.results = os.path.join(EVAL, "eval.jsonl")

    def run(self, ckpt):
        tag = f"{self.run_name}_s{step_of(ckpt)}"
        done = set()
        if os.path.exists(self.results):
            with open(self.results) as f:
                done = {(r["checkpoint"], r["eval_split"]) for r in map(json.loads, filter(str.strip, f))}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for split in self.splits:
            if (tag, split) in done:
                continue
            cmd = [sys.executable, os.path.join(ROOT, "eval", "eval_exact.py"), "--ckpt", ckpt, "--tag", tag]
            code = subprocess.run(cmd + ["--split", split, "--limit", str(self.limit)]).returncode
            if code:  # keep training; the missing row is visible in eval.jsonl
                print(f"[eval] WARNING: {tag} {split} failed with exit code {code}", flush=True)

    def on_save(self, args, state, control, **kw):
        self.run(os.path.join(args.output_dir, f"checkpoint-{state.global_step}"))


class StopAt(TrainerCallback):
    """Save and stop after a given step. The schedule still covers the full run, so the run can be continued."""

    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kw):
        if state.global_step >= self.step:
            control.should_save = control.should_training_stop = True


def shared_prompt_logps(model, input_ids, attention_mask, logits_to_keep, G):
    """Same values and gradients as the upstream function, with each group's prompt processed once instead of G times.

    One row per group: the prompt, then its G completions. A 4D attention mask lets each completion see only the
    prompt and itself, and position ids restart after the prompt for every completion.
    """
    C, P = logits_to_keep, input_ids.shape[1] - logits_to_keep
    B, dev = input_ids.shape[0] // G, input_ids.device
    prompts = input_ids[:, :P].reshape(B, G, P)
    assert (prompts == prompts[:, :1]).all(), "rows of a group must share one prompt"
    comp = input_ids[:, P:].reshape(B, G * C)
    prompt_ok = attention_mask[::G, :P].bool()
    comp_ok = attention_mask[:, P:].reshape(B, G * C).bool()

    n = prompt_ok.sum(1, keepdim=True)
    pos = torch.cat([(prompt_ok.cumsum(1) - 1).clamp(min=0), n + torch.arange(C, device=dev).repeat(G)], 1)
    L = P + G * C
    mask = torch.zeros((B, 1, L, L), dtype=torch.bool, device=dev)
    mask[:, 0, :P, :P] = torch.ones((P, P), dtype=torch.bool, device=dev).tril() & prompt_ok[:, None, :]
    mask[:, 0, P:, :P] = prompt_ok[:, None, :]
    own = torch.block_diag(*[torch.ones((C, C), device=dev).tril()] * G).bool()
    mask[:, 0, P:, P:] = own & comp_ok[:, None, :]
    diag = torch.arange(L, device=dev)
    mask[:, 0, diag, diag] = True

    # The last prompt token predicts every completion's first token; token t - 1 predicts token t.
    src = P - 1 + torch.arange(G * C, device=dev)
    src[::C] = P - 1
    logits = model(
        input_ids=torch.cat([input_ids[::G, :P], comp], 1), attention_mask=mask, position_ids=pos,
        logits_to_keep=src, use_cache=False,
    ).logits
    return selective_log_softmax(logits, comp).view(B * G, C)


def make_trainer(upstream, log_path, resume=None, callbacks=(), share_prompt=True, rollout_defaults=None, miss_weight=1.0,
                 target_weight=None, main_prompts=(), target_count=None, anchor=None, answers=None, sdpo=None, rank_penalty=True, judge=None):
    class LoggedTrainer(upstream):
        def __init__(self, *a, **kw):
            self.clock = StepClock(log_path)
            if answers is not None:
                kw["train_dataset"] = answers.prepare(kw["train_dataset"], kw["prompt2history"], kw["history2target"])
                kw["reward_funcs"] = answers.rewards(kw["args"].num_generations, rank_penalty)
                if judge:
                    kw["reward_funcs"] = judge.rewards(*kw["reward_funcs"])
            super().__init__(*a, **kw)
            assert self.accelerator.num_processes == 1, "run_grpo.py supports a single GPU only"
            self.add_callback(self.clock)
            for c in callbacks:
                self.add_callback(c)
            # rl.py turns off the fast attention kernels; they compute the same function.
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            # transformers>=4.50 overrides any parameter equal to its global default with the model's own
            # generation_config (temperature and repetition_penalty on Instruct models). Neutral unless asked otherwise.
            old = self.model.generation_config
            self.model.generation_config = GenerationConfig(
                bos_token_id=old.bos_token_id, eos_token_id=old.eos_token_id, pad_token_id=old.pad_token_id,
                **MODEL_DEFAULTS[rollout_defaults],
            )
            used = self.model._prepare_generation_config(self.generation_config, None)[0]
            names = ("do_sample", "num_beams", "temperature", "top_k", "top_p", "repetition_penalty")
            print("[rollout] effective settings:", {n: getattr(used, n) for n in names}, flush=True)
            generate = self.model.generate

            def timed(*ga, **gk):
                t = now()
                out = generate(*ga, **gk)
                self.clock.rollout += now() - t
                return out

            self.model.generate = timed
            self.anchors = Anchors(self.processing_class, **anchor) if anchor else None
            self.only_beams = False
            if sdpo:
                self.pairs, self.sdpo_beta = Pairs(self.processing_class, sdpo["info_file"], self.num_generations - 1, sdpo["seed"]), sdpo["beta"]

        def train(self, *a, **kw):
            return super().train(resume_from_checkpoint=resume)

        def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep):
            if self.only_beams:  # S-DPO scores the target and its negatives itself; skip the reference pass on the rollouts
                return torch.zeros(len(input_ids), logits_to_keep, device=input_ids.device)
            if not share_prompt:
                return super()._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep)
            G, A = self.num_generations, self.anchors
            if A is None:
                return shared_prompt_logps(model, input_ids, attention_mask, logits_to_keep, G)
            # Upstream scores each batch twice: the SFT model in inference mode, then the policy. The first call draws the
            # anchors, both score them in the same forward pass as the rollouts, and compute_loss compares the two.
            is_ref = torch.is_inference_mode_enabled()
            if is_ref:
                self.anchor_rows = A.draw(input_ids[:, -logits_to_keep:], G, self.state.global_step)
            ids, mask = A.append(input_ids, attention_mask, logits_to_keep, G, self.anchor_rows, self.processing_class.pad_token_id)
            logps, scores = A.split(shared_prompt_logps(model, ids, mask, logits_to_keep, G + A.size), G)
            if is_ref:
                self.anchor_ref = scores
            else:
                self.anchor_policy = scores
            return logps

        def sdpo_inputs(self, inputs):
            G = self.num_generations
            rows = inputs[::G]  # the sampler repeats every prompt G times
            assert all(x["prompt"] == rows[i // G]["prompt"] for i, x in enumerate(inputs))
            enc = self.processing_class([x["prompt"] for x in rows], return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False)
            targets = [x[COLUMN] for x in rows]
            if sdpo["negatives"] == "beam":
                self.only_beams = True
                beams = super()._prepare_inputs(inputs)["completion_ids"]  # the GRPO rollouts; their rewards are only logged
                self.only_beams = False
                items, found, filled = self.pairs.from_beams(targets, self.state.global_step, beams)
                self._metrics["sdpo_beam_has_target"].append(found)
                self._metrics["sdpo_random_fill"].append(filled)
            else:
                items = self.pairs.draw(targets, self.state.global_step)
            prompt, mask = enc["input_ids"], enc["attention_mask"]
            if self.max_prompt_length is not None:
                prompt, mask = prompt[:, -self.max_prompt_length:], mask[:, -self.max_prompt_length:]
            comp = self.pairs.tokens[items].flatten(0, 1)
            batch = Trainer._prepare_inputs(self, {
                "input_ids": torch.cat([prompt.repeat_interleave(G, 0), comp], 1),
                "attention_mask": torch.cat([mask.repeat_interleave(G, 0), torch.ones_like(comp)], 1)})
            with torch.inference_mode():
                batch["ref"] = shared_prompt_logps(self.ref_model, batch["input_ids"], batch["attention_mask"], 3, G)
            return batch

        def sdpo_step(self, model, batch):
            G, ref = self.num_generations, batch["ref"].clone()
            logps = shared_prompt_logps(model, batch["input_ids"], batch["attention_mask"], 3, G)
            policy, ref_sum = logps.sum(1).view(-1, G), ref.sum(1).view(-1, G)
            with torch.no_grad():
                d = policy - ref_sum
                self._metrics["sdpo_margin"].append((d[:, 0] - d[:, 1:].mean(1)).mean().item())
                self._metrics["sdpo_win"].append((policy[:, 0] > policy[:, 1:].max(1).values).float().mean().item())
            return sdpo_loss(policy, ref_sum, self.sdpo_beta)

        def compute_loss(self, model, inputs, *a, **kw):
            if sdpo:
                return self.sdpo_step(model, inputs)
            loss = super().compute_loss(model, inputs, *a, **kw)
            if self.anchors is None:
                return loss
            kl = anchor_kl(self.anchor_ref.clone(), self.anchor_policy)
            self.anchor_ref = self.anchor_policy = None  # each pair is used once; also frees the graph
            self._metrics["anchor_kl"].append(kl.item())
            return loss + self.anchors.weight * kl

        def _prepare_inputs(self, inputs):
            if sdpo:
                return self.sdpo_inputs(inputs)
            out = super()._prepare_inputs(inputs)
            # The advantage is exactly 0 when all rewards in a group are equal
            adv = out["advantages"].view(-1, self.num_generations)
            self._metrics["frac_groups_zero_variance"].append((adv == 0).all(dim=1).float().mean().item())
            if judge:
                r = out["sliced_rewards"].view(-1, self.num_generations)
                hit = (r == 1).any(dim=1)  # credit is always below 1
                self._metrics["judge_groups_hit"].append(hit.float().mean().item())
                self._metrics["judge_groups_credit_only"].append((~hit & (adv != 0).any(dim=1)).float().mean().item())
                self._metrics["judge_credit_mean"].append(torch.where((r > 0) & (r < 1), r, 0.0).mean().item())
                out["advantages"] = (adv * r.max(dim=1, keepdim=True).values).flatten()  # 1 with a hit, the largest credit without
            if miss_weight != 1:
                out["advantages"] = torch.where(out["advantages"] < 0, out["advantages"] * miss_weight, out["advantages"])
            if target_weight is not None:
                prompts = [x["prompt"] for x in inputs]
                w = prompt_weights(prompts, main_prompts, self.prompt2history, self.history2target, target_weight)
                assert len(w) == len(out["advantages"])
                self.log_signal(prompts, adv, w)
                out["advantages"] = out["advantages"] * torch.tensor(w, dtype=out["advantages"].dtype, device=out["advantages"].device)
                self._metrics["pop_weight_mean"].append(sum(w) / len(w))
            return out

        def log_signal(self, prompts, adv, w):
            """Per popularity group of the target, in this micro-batch: next-item groups, groups with a learning signal
            (a hit, so nonzero advantages), and the same weighted. Logged as counts, averaged over micro-batches."""
            G = self.num_generations
            n, s, sw = [0.0] * 3, [0.0] * 3, [0.0] * 3
            for g, hit in enumerate((adv != 0).any(dim=1).tolist()):
                p = prompts[g * G]
                if p not in main_prompts:
                    continue
                b = popularity_group(target_count[self.history2target[self.prompt2history[p]].strip('\n"')])
                n[b] += 1
                if hit:
                    s[b] += 1
                    sw[b] += w[g * G]
            for b, name in enumerate(POP_GROUPS):
                self._metrics[f"groups_{name}"].append(n[b])
                self._metrics[f"signal_{name}"].append(s[b])
                self._metrics[f"signal_w_{name}"].append(sw[b])

        def log(self, logs, start_time=None):
            if "loss" in logs:
                c = self.clock
                self._metrics["rollout_time"].append(c.rollout)
                self._metrics["train_step_time"].append(c.step - c.rollout)
                peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                self._metrics["gpu_mem_peak"].append(peak)
            super().log(logs, start_time)

    return LoggedTrainer


POP_GROUPS = ("rare", "mid", "popular")  # target counted as a next item in training: 0 to 5, 6 to 60, over 60


def popularity_group(count):
    return 0 if count <= 5 else 1 if count <= 60 else 2


def target_counts(train_file):
    """Target SID -> number of training rows with it as the next item."""
    with open(train_file, newline="") as f:
        return collections.Counter(r["item_sid"].strip() for r in csv.DictReader(f))


def popularity_weights(count, alpha):
    """Target SID -> (c + 1)^-alpha, normalized to mean 1 over the rows of the training file (one next-item prompt each)."""
    raw = {t: (c + 1.0) ** -alpha for t, c in count.items()}
    norm = sum(raw[t] * c for t, c in count.items()) / sum(count.values())
    return {t: w / norm for t, w in raw.items()}


def prompt_weights(prompts, main_prompts, prompt2history, history2target, target_weight):
    """Weight of each rollout: by its target's popularity for next-item prompts, 1 for auxiliary prompts."""
    return [target_weight[history2target[prompt2history[p]].strip('\n"')] if p in main_prompts else 1.0 for p in prompts]


def recording(dataset_cls, sink):
    """Subclass that adds every prompt it builds to sink, to tell next-item prompts from auxiliary ones."""
    class Recording(dataset_cls):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            sink.update(self.prompt2history)

    return Recording


class NoPrompts(torch.utils.data.Dataset):
    """Stands in for an auxiliary RL dataset that is switched off."""

    def __init__(self, *a, **kw):
        self.prompt2history, self.history2target = {}, {}

    def __len__(self):
        return 0

    def __getitem__(self, i):
        raise IndexError(i)


class DeviceOnly:
    """rl.py loads an extra copy of the model, but rule/ranking rewards only use its .device. Skip that memory."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def from_pretrained(cls, *a, **kw):
        return cls()


def main(
    log_jsonl, output_dir, max_steps=-1, save_steps=0.1, optim=None, state_dir=None, run_name=None, eval_splits="",
    eval_limit=0, share_prompt=True, rollout_defaults=None, miss_weight=1.0, main_task_only=False, pop_alpha=0.0,
    anchor=0.0, anchor_scope="near", stop_at=0, fix_labels=None, sdpo=False, sdpo_beta=1.0,
    sdpo_negatives="random", rank_penalty=True, judge=0.0, **kw
):
    assert kw.get("reward_type", "rule") in {"rule", "ranking", "ranking_only"}
    assert 0 <= miss_weight <= 1 and pop_alpha >= 0 and anchor >= 0
    assert share_prompt or not anchor, "the anchor needs the shared-prompt code"
    assert not sdpo or (fix_labels == "own" and share_prompt and not anchor and miss_weight == 1), "S-DPO needs --fix_labels own and no GRPO options"
    assert sdpo_negatives in {"random", "beam"} and (sdpo or sdpo_negatives == "random")
    assert rank_penalty in (True, False) and (rank_penalty or (fix_labels and not sdpo)), "--rank_penalty False needs --fix_labels"
    assert 0 <= judge < 1 and (not judge or (fix_labels == "own" and rank_penalty and not sdpo and miss_weight == 1)), "--judge needs --fix_labels own"
    assert not fix_labels or (kw.get("reward_type") == "ranking" and not pop_alpha and not main_task_only), "not supported together"
    assert kw.get("sync_ref_model", False) is False, "the reference model must stay fixed at SFT, or kl_to_sft is meaningless"
    log_jsonl, output_dir = os.path.abspath(log_jsonl), os.path.abspath(output_dir)
    os.makedirs(os.path.dirname(log_jsonl), exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    resume, callbacks = None, []
    if state_dir:
        state_dir = os.path.abspath(state_dir)
        os.makedirs(state_dir, exist_ok=True)
        resume = restore(output_dir, state_dir)
        callbacks.append(Persist(state_dir))  # before Evaluate: the checkpoint is safe before the slow part
    print(f"[persist] resume from: {resume}", flush=True)
    if stop_at:
        assert not resume or step_of(resume) < stop_at, f"already at step {step_of(resume)}"
        callbacks.append(StopAt(stop_at))
    if eval_splits:
        splits = eval_splits if isinstance(eval_splits, (list, tuple)) else str(eval_splits).split(",")
        evaluate = Evaluate(run_name, list(splits), eval_limit)
        callbacks.append(evaluate)
        if resume:
            evaluate.run(resume)  # in case the pod died between saving and evaluating

    # Keep log rows up to the resumed step, so the log has exactly one row per step.
    rows = []
    if resume and os.path.exists(log_jsonl):
        with open(log_jsonl) as f:
            for line in f:
                try:
                    if json.loads(line)["step"] <= step_of(resume):
                        rows.append(line if line.endswith("\n") else line + "\n")
                except ValueError:  # a line cut off when the pod died
                    pass
    with open(log_jsonl, "w") as f:
        f.writelines(rows)

    upstream_config = rl.GRPOConfig

    def config(**c):
        # No Trainer eval: each one runs rollouts on 4,866 valid rows. Checkpoints are scored by eval_exact.py instead.
        c.update(eval_strategy="no", save_only_model=not state_dir, save_steps=save_steps, max_steps=max_steps)
        c["seed"] = kw.get("seed", 42)  # rl.train seeds only its own shuffles; the Trainer reseeds from this
        if state_dir:
            c["save_total_limit"] = 1
        if optim:
            c["optim"] = optim
        return upstream_config(**c)

    rl.GRPOConfig = config
    target_weight, main_prompts, count = None, set(), None
    if pop_alpha:
        count = target_counts(kw["train_file"])
        target_weight = popularity_weights(count, pop_alpha)
        rl.SidDataset = recording(rl.SidDataset, main_prompts)  # the next-item task (the eval copy adds unused prompts)
        print(f"[pop_alpha] {pop_alpha}: weights {min(target_weight.values()):.2f} to {max(target_weight.values()):.2f}", flush=True)
    answers = None
    if fix_labels:
        answers = Answers(kw["train_file"], fix_labels)
        rl.SidDataset = answers.watch(rl.SidDataset)
        rl.RLSeqTitle2SidDataset = answers.watch(rl.RLSeqTitle2SidDataset)
        rl.RLTitle2SidDataset = answers.watch(rl.RLTitle2SidDataset, full_file=True)
    rl.ReReTrainer = make_trainer(rl.ReReTrainer, log_jsonl, resume, callbacks, share_prompt, rollout_defaults, miss_weight,
                                  target_weight, main_prompts, count,
                                  dict(info_file=kw["info_file"], weight=anchor, scope=anchor_scope, seed=kw.get("seed", 42)) if anchor else None, answers,
                                  dict(info_file=kw["info_file"], beta=sdpo_beta, seed=kw.get("seed", 42), negatives=sdpo_negatives) if sdpo else None, rank_penalty,
                                  Judge(kw["train_file"], judge) if judge else None)
    rl.AutoModelForCausalLM = DeviceOnly
    if main_task_only:
        rl.RLTitle2SidDataset = rl.RLSeqTitle2SidDataset = NoPrompts
    rl.train(output_dir=output_dir, **kw)


if __name__ == "__main__":
    fire.Fire(main)
