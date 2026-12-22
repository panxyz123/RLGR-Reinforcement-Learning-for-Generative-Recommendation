"""Wrapper around MiniOneRec sft.py: resumable across pods, and no wasted logits. Upstream code is untouched.

Run from the MiniOneRec directory. Extra flags; all others go to sft.train unchanged:
  --state_dir  persistent directory (home). After each save it holds the newest full checkpoint and the best weights.

On start, training resumes from the newest complete checkpoint found in output_dir or state_dir.
The loss is identical to upstream: logits are computed only for the positions that have labels.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())  # the MiniOneRec directory

import fire
import transformers

import sft
from train.ckpt_state import Persist, restore


def make_trainer(upstream, state_dir):
    class Trainer(upstream):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.args.restore_callback_states_from_checkpoint = True  # keep the early-stopping counter
            self.add_callback(Persist(state_dir))

        def compute_loss(self, model, inputs, *a, **kw):
            labels = inputs["labels"]
            first = int((labels != -100).any(0).nonzero()[0])
            # One extra position: the token before the first label predicts it.
            keep = min(labels.shape[1] - first + 1, labels.shape[1])
            inputs = {**inputs, "labels": labels[:, -keep:], "logits_to_keep": keep}
            return super().compute_loss(model, inputs, *a, **kw)

    return Trainer


def main(output_dir, state_dir, **kw):
    output_dir, state_dir = os.path.abspath(output_dir), os.path.abspath(state_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)
    resume = restore(output_dir, state_dir)
    print(f"[persist] resume from: {resume}", flush=True)
    sft.transformers.Trainer = make_trainer(transformers.Trainer, state_dir)
    sft.train(output_dir=output_dir, resume_from_checkpoint=resume, **kw)


if __name__ == "__main__":
    fire.Fire(main)
