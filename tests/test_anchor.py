"""Out-of-rollout anchor: item draw, scoring, and the properties the loss should have."""
import pytest
import torch
from helpers import HAS_UPSTREAM, INFO, WHY, model, rollouts, tokenizer
from test_scoring import upstream_dir  # noqa: F401  (runs automatically here too)

from train.anchor import SCOPES, Anchors, anchor_kl

pytestmark = pytest.mark.skipif(not HAS_UPSTREAM, reason=WHY)
G = 16


@pytest.mark.parametrize("scope", SCOPES)
def test_draw(scope):
    tok = tokenizer()
    _, ids, _, C = rollouts(tok)
    a, b = (Anchors(tok, INFO, 0.1, scope=scope) for _ in range(2))
    before = torch.get_rng_state()
    rows = a.draw(ids[:, -C:], G, 7)
    assert torch.equal(before, torch.get_rng_state()), "the draw must not touch the random stream of the rollouts"
    assert torch.equal(rows, b.draw(ids[:, -C:], G, 7)), "the same step must give the same items after a restart"
    assert not torch.equal(rows, a.draw(ids[:, -C:], G, 8))
    for r, sampled in zip(rows, ids[:, -C:-C + 3].view(-1, G, 3)):
        used = {a.row[tuple(x)] for x in sampled.tolist()}
        assert len(set(r.tolist())) == a.size and not set(r.tolist()) & used
        near = torch.isin(a.a[r], a.a[list(used)])
        assert near.all() if scope == "near" else near.sum() >= a.size // 2


@pytest.mark.parametrize("scope", SCOPES)
def test_scores(scope):
    from train.run_grpo import shared_prompt_logps

    tok = tokenizer()
    m, (prompts, ids, mask, C) = model(tok), rollouts(tok)
    a = Anchors(tok, INFO, 0.1, scope=scope)
    rows = a.draw(ids[:, -C:], G, 1)
    with torch.no_grad():
        plain = shared_prompt_logps(m, ids, mask, C, G)
        both, scores = a.split(shared_prompt_logps(m, *a.append(ids, mask, C, G, rows, tok.pad_token_id), C, G + a.size), G)
        ok, worst = mask[:, -C:].bool(), 0.0
        for b, p in enumerate(prompts):
            items = a.tokens[rows[b]]
            lp = m(torch.cat([torch.tensor([p]).expand(a.size, -1), items], 1)).logits[:, -4:-1].log_softmax(-1)
            worst = max(worst, (lp.gather(2, items[:, :, None]).sum((1, 2)) - scores[b]).abs().max().item())
    roll = (plain - both)[ok].abs().max().item()
    print(f"{scope}: rollout log-probabilities change by at most {roll:.1e}, anchor scores differ from one-by-one scoring by at most {worst:.1e}")
    assert roll < 5e-6 and worst < 2e-5


def test_loss():
    s = torch.tensor([[-8.0, -9.0, -10.0]])
    assert anchor_kl(s, s).item() == 0
    assert abs(anchor_kl(s, s - 2).item()) < 1e-6, "moving all anchors together must cost nothing"
    assert abs(anchor_kl(s, torch.tensor([[-10.0, -9.0, -10.0]])).item() - 0.474) < 1e-3
    x = torch.tensor([[-10.0, -9.0, -10.0]], requires_grad=True)
    anchor_kl(s, x).backward()
    assert torch.allclose(x.grad, x.detach().softmax(1) - s.softmax(1), atol=1e-6)
