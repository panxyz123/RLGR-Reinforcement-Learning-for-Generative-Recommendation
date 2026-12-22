"""Persist Trainer checkpoints outside pod-local disk and restore them. Shared by run_sft.py and run_grpo.py."""
import glob
import json
import os
import shutil

from transformers import TrainerCallback

STATE = "trainer_state.json"


def step_of(path):
    return int(path.rstrip("/").rsplit("-", 1)[1])


def complete(path):
    """trainer_state.json is written last by the Trainer, and last by replace_dir below."""
    try:
        with open(os.path.join(path, STATE)) as f:
            return json.load(f)["global_step"] == step_of(path) and os.path.exists(os.path.join(path, "optimizer.pt"))
    except (OSError, ValueError, KeyError):
        return False


def replace_dir(src, slot, weights_only):
    """Make slot hold only a copy of src. The old copy goes first, to keep peak home usage low; src stays intact."""
    dst = os.path.join(slot, os.path.basename(src))
    shutil.rmtree(slot, ignore_errors=True)
    os.makedirs(dst)
    names = [n for n in os.listdir(src) if os.path.isfile(os.path.join(src, n)) and n != STATE]
    if weights_only:
        names = [n for n in names if n not in {"optimizer.pt", "scheduler.pt"} and not n.startswith("rng_state")]
    for n in names:
        shutil.copyfile(os.path.join(src, n), os.path.join(dst, n))
    shutil.copyfile(os.path.join(src, STATE), os.path.join(dst, STATE + ".tmp"))
    os.replace(os.path.join(dst, STATE + ".tmp"), os.path.join(dst, STATE))


class Persist(TrainerCallback):
    """After each save, state_dir holds the newest full checkpoint and the best weights (if a best is tracked)."""

    def __init__(self, state_dir):
        self.last, self.best = os.path.join(state_dir, "last"), os.path.join(state_dir, "best")

    def copy(self, src, slot, weights_only):
        try:
            replace_dir(src, slot, weights_only)
            print(f"[persist] {os.path.basename(src)} -> {slot}", flush=True)
        except OSError as e:  # over quota: keep training, the copy in output_dir is still good
            shutil.rmtree(slot, ignore_errors=True)
            print(f"[persist] WARNING: could not write {slot}: {e}", flush=True)

    def on_save(self, args, state, control, **kw):
        best = state.best_model_checkpoint
        if best and not glob.glob(os.path.join(self.best, os.path.basename(best), STATE)):
            self.copy(best, self.best, weights_only=True)
        self.copy(os.path.join(args.output_dir, f"checkpoint-{state.global_step}"), self.last, weights_only=False)


def restore(output_dir, state_dir):
    """Return the checkpoint to resume from, or None. Copies persisted checkpoints back if output_dir was wiped."""
    for slot in ("last", "best"):
        for src in glob.glob(os.path.join(state_dir, slot, "checkpoint-*")):
            dst = os.path.join(output_dir, os.path.basename(src))
            if os.path.exists(os.path.join(src, STATE)) and not os.path.exists(os.path.join(dst, STATE)):
                shutil.copytree(src, dst, dirs_exist_ok=True)
    found = [p for p in glob.glob(os.path.join(output_dir, "checkpoint-*")) if complete(p)]
    return max(found, key=step_of) if found else None
