"""Write a bfloat16 copy of a checkpoint, half the size. eval_exact.py loads bfloat16 anyway, so scores do not change.

Usage: python train/shrink_ckpt.py SRC DST      (runs on CPU)
"""
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

src, dst = sys.argv[1:]
assert os.path.isdir(src), f"{src} does not exist"
assert not os.path.exists(dst), f"{dst} already exists"
AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16).save_pretrained(dst)
AutoTokenizer.from_pretrained(src).save_pretrained(dst)
