"""The faster code paths return the same numbers as scoring each sequence on its own or as the upstream code."""
import os
import sys

import pytest
import torch
from helpers import HAS_UPSTREAM, INFO, REPO, WHY, model, rollouts, sids, tokenizer

pytestmark = pytest.mark.skipif(not HAS_UPSTREAM, reason=WHY)


@pytest.fixture(scope="module", autouse=True)
def upstream_dir():
    """run_grpo.py and run_sft.py import upstream modules from the working directory."""
    old = os.getcwd()
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    yield
    os.chdir(old)


def upstream_logps(m, ids, mask, keep):
    from minionerec_trainer import ReReTrainer

    class Stub:
        temperature = 1.0

    return ReReTrainer._get_per_token_logps(Stub(), m, ids, mask, keep)


def test_shared_prompt_scoring_equals_upstream(record_property):
    from train.run_grpo import shared_prompt_logps

    tok = tokenizer()
    m, (_, ids, mask, C) = model(tok), rollouts(tok)
    ok = mask[:, -C:].bool()
    values, grads = [], []
    for f in (lambda: upstream_logps(m, ids, mask, C), lambda: shared_prompt_logps(m, ids, mask, C, 16)):
        m.zero_grad()
        x = f()
        x[ok].sum().backward()
        values.append(x.detach()[ok])
        grads.append(torch.cat([p.grad.flatten() for p in m.parameters()]))
    dv = (values[0] - values[1]).abs().max().item()
    dg = ((grads[0] - grads[1]).norm() / grads[0].norm()).item()
    print(f"largest log-probability difference {dv:.1e}, relative gradient difference {dg:.1e}")
    assert dv < 5e-6 and dg < 1e-5


def test_prefix_tree_scoring_equals_one_by_one():
    from eval.eval_exact import Trie, score

    tok = tokenizer()
    m, prompts = model(tok), rollouts(tok)[0]
    got = score(m, Trie(tok, INFO), prompts, tok.eos_token_id, "cpu")
    pick = torch.arange(0, len(sids()), 37)
    items = torch.tensor([tok.encode(sids()[i], add_special_tokens=False) for i in pick])
    worst = 0.0
    for b, p in enumerate(prompts):
        x = torch.cat([torch.tensor([p]).expand(len(items), -1), items], 1)
        with torch.no_grad():
            lp = m(x).logits[:, -4:-1].log_softmax(-1)
        want = lp.gather(2, items[:, :, None]).sum((1, 2))
        worst = max(worst, (got[b, pick] - want).abs().max().item())
    print(f"largest score difference over {len(pick)} SIDs and {len(prompts)} prompts {worst:.1e}")
    assert worst < 2e-5


def test_sft_loss_equals_upstream():
    from transformers import Trainer, TrainingArguments
    from train.run_sft import make_trainer

    tok = tokenizer()
    m, (_, ids, mask, C) = model(tok), rollouts(tok)
    labels = ids.clone()
    labels[:, :-C] = -100
    labels[mask == 0] = -100
    args = TrainingArguments(output_dir="/tmp/rlgr_test", report_to=[], use_cpu=True)
    batch = {"input_ids": ids, "attention_mask": mask, "labels": labels}
    a, b = (cls(model=m, args=args).compute_loss(m, dict(batch)).item() for cls in (Trainer, make_trainer(Trainer, "/tmp/rlgr_test/state")))
    print(f"loss {a:.6f} vs {b:.6f}")
    assert abs(a - b) < 1e-5
