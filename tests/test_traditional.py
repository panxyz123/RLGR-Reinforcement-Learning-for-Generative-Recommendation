"""The traditional baseline against slow, independent reimplementations on the real data, through the code the run uses."""
import collections
import math
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from helpers import HAS_UPSTREAM, REPO, WHY

pytestmark = pytest.mark.skipif(not HAS_UPSTREAM, reason=WHY)
pytest.importorskip("lightgbm")


@pytest.fixture(scope="module")
def runner():
    from baselines.run_traditional import Runner

    out = tempfile.mkdtemp()
    return Runner(SimpleNamespace(repo=REPO, smoke=False, out=out, eval_out=out))


def test_rows_match_the_generative_evaluation(runner):
    """Same test rows, same order, same SID rows as eval_exact.py and the paired comparisons."""
    from analysis.analyze_dynamics import rows

    with open(os.path.join(REPO, "data", "Amazon", "info", "Office_Products_5_2016-10-2018-11.txt")) as f:
        sids = list(dict.fromkeys(line.split("\t")[0].strip() for line in f))
    held = rows(REPO, "test")
    assert [u for u, _ in held] == runner.d.test["user"].tolist()
    assert [t for _, t in held] == [sids[i] for i in runner.d.test["target"]]


def test_item_cf(runner):
    from baselines import channels as ch

    d, s = runner.d, dict(decay=0.8, damp=0.25, backward=0.5)
    n, part = d.n_items, {k: v[:4000] for k, v in d.train.items()}
    fwd, freq = collections.defaultdict(float), collections.Counter()
    for h, t in zip(part["hist"], part["item"]):
        items = [x for x in h if x < n]
        freq.update(items + [t])
        for gap, x in enumerate(reversed(items)):
            fwd[x, t] += 0.8**gap
    fast = ch.decayed(d.test["hist"][:5], n, 0.8) @ ch.item_cf(part, n, **s)
    for row, h in enumerate(d.test["hist"][:5]):
        items = [x for x in h if x < n]
        for t in range(0, n, 37):
            slow = sum(0.8**gap * (fwd[x, t] + 0.5 * fwd[t, x]) / math.sqrt(max(freq[x], 1)) / max(freq[t], 1) ** 0.25
                       for gap, x in enumerate(reversed(items)))
            assert abs(slow - fast[row, t]) < 1e-4


def test_sid_scores_and_ranks(runner):
    from baselines.run_traditional import of_target, rank_matrix, target_rank

    d, rng = runner.d, np.random.default_rng(0)
    items = rng.integers(0, 50, (3, d.n_items)).astype(np.float32)  # many ties
    s, pop = d.to_sids(items), runner.pop(d.train)
    ranks = rank_matrix(s, pop)
    split = {"target": rng.integers(0, d.n_sids, 3)}
    assert (target_rank(s, pop, split) == of_target(ranks, split)).all()
    for r in range(3):
        best = collections.defaultdict(lambda: -math.inf)
        for i, k in enumerate(d.sid):
            best[k] = max(best[k], items[r, i])
        assert all(best[k] == s[r, k] for k in range(d.n_sids))
        assert sorted(ranks[r]) == list(range(1, d.n_sids + 1))
        for k in range(0, d.n_sids, 101):
            above = sum((best[j], pop[j]) > (best[k], pop[k]) for j in range(d.n_sids))
            tied = sum((best[j], pop[j]) == (best[k], pop[k]) for j in range(d.n_sids))
            assert above < ranks[r, k] <= above + tied


def test_sasrec_uses_the_whole_history_and_ignores_padding(runner):
    from baselines import channels as ch

    d = runner.d
    model = ch.SASRec(d.n_items, 32, 0.0).eval()
    h = d.test["hist"][[int(np.argmax((d.test["hist"] < d.n_items).sum(1)))]].copy()
    a = ch.sasrec_scores(model, h)
    h2 = h.copy()
    h2[0, 0] = (h[0, 0] + 1) % d.n_items
    assert np.abs(ch.sasrec_scores(model, h2) - a).max() > 1e-6, "the oldest purchase must matter"
    short = np.full((1, ch.LEN), d.n_items)
    short[0, -2:] = h[0, -2:]
    before = ch.sasrec_scores(model, short)
    with torch.no_grad():
        model.pos.weight[: ch.LEN - 2] += 1  # positions that hold only padding
    assert np.abs(ch.sasrec_scores(model, short) - before).max() < 1e-5


def test_final_rank(runner):
    """Reranking permutes the 500 candidates; a target outside them keeps its retrieval rank."""
    d, n = runner.d, 200
    part = {k: v[:n] for k, v in d.test.items()}
    runner.cf, runner.content = dict(decay=0.8, damp=0.25, backward=0.5), dict(decay=0.8)
    runner.sas = {"hit@500": dict(dim=16, dropout=0.2, lr=1e-3, epochs=1)}
    runner.fusion = dict(k=60, item_cf=1.0, sasrec=0.5, content=0.5, popular=0.25)
    scored = runner.fit({k: v[:3000] for k, v in d.train.items()}, 42)(part["hist"])
    cand, feats, fused = runner.candidates(scored, part["hist"])
    from baselines.run_traditional import FEATURES
    assert FEATURES[9] == "fused_rank"
    model = SimpleNamespace(predict=lambda x: x[:, 9])  # highest score for the last candidate
    old, new = runner.final_rank(None, part, cand, feats, fused), runner.final_rank(model, part, cand, feats, fused)
    inside = old <= 500
    assert 0 < inside.sum() < n
    assert (new[inside] == 501 - old[inside]).all() and (new[~inside] == old[~inside]).all()
