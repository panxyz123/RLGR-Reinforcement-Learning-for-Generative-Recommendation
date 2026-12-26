"""Corrected reward labels against answers rebuilt from the raw files, for every training prompt that rl.py builds."""
import ast
import collections
import csv
import json
import os

import pytest
from helpers import HAS_UPSTREAM, NAME, REPO, WHY
from test_scoring import upstream_dir  # noqa: F401

from train.labels import COLUMN, Answers, strip

pytestmark = pytest.mark.skipif(not HAS_UPSTREAM, reason=WHY)
DATA = os.path.join(REPO, "data", "Amazon")
G = 16


@pytest.fixture(scope="module")
def built():
    """The datasets exactly as rl.train builds them, through the wrapped classes, and rl.py's own label dicts."""
    import data as upstream

    train, valid = (os.path.join(DATA, s, NAME + ".csv") for s in ("train", "valid"))
    index = os.path.join(DATA, "index", "Office_Products.")
    a, cat = Answers(train, "all"), "office products"
    Sid, Title, Seq = a.watch(upstream.SidDataset), a.watch(upstream.RLTitle2SidDataset, full_file=True), a.watch(upstream.RLSeqTitle2SidDataset)
    parts = {
        "next item, SID history": Sid(train, category=cat, sample=-1),
        "title or description to SID": Title(item_file=index + "item.json", index_file=index + "index.json", category=cat, sample=-1),
        "next item, title history": Seq(train, category=cat, sample=10000)}
    p2h, h2t = {}, {}
    for d in [*parts.values(), Sid(valid, category=cat, sample=-1)]:
        p2h.update(d.prompt2history)
        h2t.update(d.history2target)
    return a, parts, p2h, h2t


def test_answers(built):
    a, parts, p2h, h2t = built
    with open(os.path.join(DATA, "train", NAME + ".csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    by_sid, by_title = collections.defaultdict(set), collections.defaultdict(set)
    for r in rows:
        by_sid[", ".join(ast.literal_eval(r["history_item_sid"]))].add(r["item_sid"])
        by_title[", ".join(f'"{t}"' for t in ast.literal_eval(r["history_item_title"]))].add(r["item_sid"])
    with open(os.path.join(DATA, "index", "Office_Products.item.json")) as f:
        titles = {v["title"] for v in json.load(f).values()}

    middle = lambda p, left, right: p.split(left, 1)[1].rsplit(right, 1)[0]  # noqa: E731
    for x in parts["next item, SID history"]:
        assert a.sets[x["prompt"]] == by_sid[middle(x["prompt"], "interacted with items ", " in chronological order")]
    for x in parts["next item, title history"]:
        assert a.sets[x["prompt"]] == by_title[middle(x["prompt"], "historical interactive items: ", ", can you recommend")]
    swapped = 0
    for name, d in parts.items():
        prompts = [x["prompt"] for x in d]
        assert all(strip(x["completion"]) in a.sets[x["prompt"]] for x in d), "a row's own answer must be a hit"
        label = [strip(h2t[p2h[p]]) for p in prompts]
        wrong = sum(t not in a.sets[p] for p, t in zip(prompts, label))
        own = sum(t != strip(x["completion"]) for x, t in zip(d, label))
        print(f"{name}: {len(prompts)} prompts, {sum(len(a.sets[p]) > 1 for p in prompts)} with several correct items; upstream rewards "
              f"{own} against another item than their own answer, {wrong} against an item that is no correct answer")
        if name.startswith("title"):
            swapped = sum(t not in a.sets[p] and p2h[p] in titles for p, t in zip(prompts, label))
            print(f"  of these, {swapped} title prompts take the next item of a one-item title history")
    assert swapped > 0


def test_rewards(built):
    """Equal to rl.py's formula with the set of answers in place of the single target."""
    a, parts, *_ = built
    rule, rank = a.rewards(G)
    d = parts["next item, SID history"]
    p = next(x["prompt"] for x in d if len(a.sets[x["prompt"]]) >= 3)
    good, bad = sorted(a.sets[p])[:2], [s for s in a.sets[d[0]["prompt"]] | a.sets[d[5]["prompt"]] if s not in a.sets[p]][0]
    group, kw = [bad] * G, {COLUMN: [good[0]] * G}
    group[3], group[9] = good[0] + "\n", good[1]
    import math
    w = [1 / math.log2(i + 2) for i in range(G)]
    assert rule([p] * G, group, **kw) == [1.0 if i in (3, 9) else 0.0 for i in range(G)]
    assert rank([p] * G, group, **kw) == pytest.approx([0 if i in (3, 9) else -w[i] / sum(w) for i in range(G)])
    assert rank([p] * 2 * G, group + [bad] * G, **{COLUMN: [good[0]] * 2 * G})[G:] == [0.0] * G, "a group without a hit gets no penalty"

    own_rule, own_rank = Answers(a.train_file, "own").rewards(G)
    assert own_rule([p] * G, group, **kw) == [float(i == 3) for i in range(G)], "only the row's own target is a hit"
    assert own_rank([p] * G, group, **kw) == pytest.approx([0 if i == 3 else -w[i] / sum(w) for i in range(G)])
