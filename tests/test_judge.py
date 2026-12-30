"""The judge's credit against ranks computed as in analysis/select_judge.py, for the prompts that rl.py builds."""
import json
import math
import os

import numpy as np
import pytest
from helpers import HAS_UPSTREAM, NAME, REPO, WHY
from test_scoring import upstream_dir  # noqa: F401

from baselines import channels as ch
from baselines.run_traditional import rank_matrix
from rlgr_paths import TRADITIONAL
from train.judge import DAMP, TOP, Judge
from train.labels import COLUMN, Answers

pytestmark = pytest.mark.skipif(not HAS_UPSTREAM, reason=WHY)
DATA = os.path.join(REPO, "data", "Amazon")
G, CREDIT = 16, 0.3


def test_judge(upstream_dir):  # noqa: F811
    import data as upstream

    train, index = os.path.join(DATA, "train", NAME + ".csv"), os.path.join(DATA, "index", "Office_Products.")
    judge, cat = Judge(train, CREDIT), "office products"
    sid = upstream.SidDataset(train, category=cat, sample=-1)
    title = upstream.RLSeqTitle2SidDataset(train, category=cat, sample=10000)
    single = upstream.RLTitle2SidDataset(item_file=index + "item.json", index_file=index + "index.json", category=cat, sample=-1)
    for x in [*sid, *title]:  # every prompt with a history is known to the judge
        assert isinstance(judge.approved(x["prompt"]), dict)
    assert all(judge.approved(x["prompt"]) == {} for x in single)

    d = ch.Data(REPO)
    with open(os.path.join(TRADITIONAL, "chosen.json")) as f:
        setting = {**json.load(f)["item_cf"], "damp": DAMP}
    with open(os.path.join(DATA, "info", NAME + ".txt")) as f:
        names = list(dict.fromkeys(line.split("\t")[0].strip() for line in f))
    pick = np.random.default_rng(0).choice(len(sid), 300, replace=False)
    score = d.to_sids(ch.decayed(d.train["hist"][pick], d.n_items, setting["decay"]) @ ch.item_cf(d.train, d.n_items, **setting))
    rank = rank_matrix(score, np.bincount(d.train["target"], minlength=d.n_sids).astype(np.float32))
    mixed = 0
    rule, pen = judge.rewards(*Answers(train, "own").rewards(G))
    w = [1 / math.log2(i + 2) for i in range(G)]
    for k, i in enumerate(pick):
        prompt = sid[int(i)]["prompt"]
        want = {names[j]: CREDIT * (1 - (rank[k, j] - 1) / TOP) for j in np.where((rank[k] <= TOP) & (score[k] > 0))[0]}
        got = judge.approved(prompt)
        assert got.keys() == want.keys() and all(abs(got[s] - want[s]) < 1e-9 for s in want)
        # a group with the target, approved misses and other misses
        target = sid[int(i)]["completion"].strip()
        good, bad = [s for s in want if s != target][:3], [names[j] for j in np.where(rank[k] > 1000)[0] if names[j] != target][:12]
        if len(good) < 3:
            continue
        mixed += 1
        group = [good[0], bad[0], target, good[1], *bad[1:11], good[2], bad[11]]
        kw = dict(prompts=[prompt] * G, completions=[s + "\n" for s in group], **{COLUMN: [target] * G})
        total = [a + b for a, b in zip(rule(**kw), pen(**kw))]
        for j, s in enumerate(group):
            assert total[j] == pytest.approx(1 if s == target else want[s] if s in good else -w[j] / sum(w))
    assert mixed > 200
