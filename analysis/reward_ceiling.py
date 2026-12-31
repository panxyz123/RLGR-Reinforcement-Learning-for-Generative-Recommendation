"""How much could a reward model improve the head? CPU, validation data only, nothing is trained with RL.

GRPO teaches the model to reorder the 16 candidates it generates. Reordering the SFT top 16 directly by a reward model, without
any training, is therefore a rough upper bound on the head gain that this reward can give.

Reward models, fitted on the training rows with the settings of results/traditional/chosen.json:
  co-purchase   the judge of P3-23 (popularity damped)
  LightGBM      the ranker of the two-stage recommender, trained out of fold; it combines co-purchase, SASRec, text and
                popularity features

Rule fixed on Dec 30, 2026, before the result existed: a run with the LightGBM reward is worth training only if NDCG@10 after
LightGBM reordering is higher than that of the corrected-label GRPO model on the same rows (95% interval above 0, clustered by
user). Rows: validation rows whose history is not in training. The settings of the reward models were chosen on validation, a
small advantage for them.

In addition, not part of the rule: hit@1 and hit@10; the ranker averaged with the SFT order (reciprocal ranks); and, since GRPO
pushes down every candidate below the group mean, how many candidates that would be and how many of them follow the same last
purchase in a training row.

Usage: python analysis/reward_ceiling.py [--repo <MiniOneRec>]
"""
import argparse
import collections
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import clustered, show  # noqa: E402
from baselines import channels as ch  # noqa: E402
from baselines.run_traditional import CHANNELS, SEEDS, Runner, rank_matrix  # noqa: E402
from rlgr_paths import DUMPS, REPO, TRADITIONAL  # noqa: E402
from train.judge import DAMP  # noqa: E402

G = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    r = Runner(SimpleNamespace(repo=a.repo, smoke=False, out=TRADITIONAL, eval_out=TRADITIONAL))
    with open(os.path.join(TRADITIONAL, "chosen.json")) as f:
        c = json.load(f)
    r.cf, r.content, r.sas, r.fusion = c["item_cf"], c["content"], c["sasrec"], c["fusion"]
    d, n, va = r.d, r.d.n_items, r.d.valid
    pop = r.pop(d.train)

    def dump(tag):
        with np.load(os.path.join(DUMPS, f"topk_{tag}_valid_{len(va['item'])}.npz")) as z:
            assert (z["target"] == va["target"]).all()
            return z["items"].astype(int)

    sft, grpo = dump("sft_full"), dump("grpo_own_seed1")
    cand, target = sft[:, :G], va["target"][:, None]
    seen = {tuple(h) for h in d.train["hist"].tolist()}
    clean = np.array([tuple(h) not in seen for h in va["hist"].tolist()])

    scored = r.fit(d.train, SEEDS[0])(va["hist"])
    s, ranks, extra, _ = scored
    fused = r.fuse(ranks, r.fusion)
    fr = rank_matrix(fused, pop)
    take = lambda m: np.take_along_axis(m, cand, 1).astype(np.float32)  # noqa: E731
    X = np.stack([take(m) for x in CHANNELS for m in (s[x], ranks[x])] + [  # the features of Runner.candidates, same order
        take(fused), take(fr), take(extra["last_item_cf"]), take(extra["last_content"]),
        np.repeat((va["hist"] < n).sum(1)[:, None], G, 1).astype(np.float32), take(extra["bought_before"])], 2)
    top500, feats, _ = r.candidates(scored, va["hist"])  # check the copy where both exist
    row, col = next((i, j) for i in range(len(cand)) for j in range(G) if cand[i, j] in top500[i])
    assert np.array_equal(X[row, col], feats[row, np.flatnonzero(top500[row] == cand[row, col])[0]])
    model = r.train_ranker(r.ranker_data(SEEDS[0]), SEEDS[0], None, **c["ranker"])
    lgbm = model.predict(X.reshape(-1, X.shape[2])).reshape(cand.shape)
    cf = take(d.to_sids(ch.decayed(va["hist"], n, r.cf["decay"]) @ ch.item_cf(d.train, n, **{**r.cf, "damp": DAMP})))

    place = lambda score: np.argsort(np.argsort(-score, axis=1, kind="stable"), axis=1) + 1  # noqa: E731
    first = np.broadcast_to(np.arange(1, G + 1), cand.shape)
    found = cand == target

    def rank_after(order):
        return np.where(found.any(1), (order * found).sum(1), 10**6)

    in_grpo = grpo == target
    rank = {"SFT": rank_after(first), "co-purchase": rank_after(place(cf)), "LightGBM": rank_after(place(lgbm)),
            "LightGBM + SFT order": rank_after(place(1 / (10 + place(lgbm)) + 1 / (10 + first))),
            "GRPO, corrected labels": np.where(in_grpo.any(1), in_grpo.argmax(1) + 1, 10**6)}
    f = {"NDCG@10": lambda x: np.where(x <= 10, 1 / np.log2(x + 1), 0), "hit@1": lambda x: (x <= 1).astype(float), "hit@10": lambda x: (x <= 10).astype(float)}
    user = va["user"]
    print(f"\n{clean.sum()} validation rows with a history not in training; the target is in the SFT top {G} in {100 * found[clean].any(1).mean():.1f}%\n")
    for k, x in rank.items():
        print(f"  {k:24}" + "  ".join(f"{m} {100 * g(x)[clean].mean():5.2f}" for m, g in f.items()))
    for base in ("GRPO, corrected labels", "SFT"):
        print(f"\n  minus {base}")
        for k, x in rank.items():
            if k != base:
                print(f"  {k:24}" + "  ".join(f"{m} {show(clustered(g(x) - g(rank[base]), user, clean))}" for m, g in f.items()))
    m, e = clustered(f["NDCG@10"](rank["LightGBM"]) - f["NDCG@10"](rank["GRPO, corrected labels"]), user, clean)
    print(f"\n  rule: {'worth training' if m > e else 'not worth training'}")

    after = collections.defaultdict(set)
    for h, t in zip(d.train["hist"][:, -1], d.train["target"]):
        after[h].add(t)
    related = np.array([[i in after[h] for i in x] for h, x in zip(va["hist"][:, -1], cand)]) & ~found
    print(f"\nCandidates below the group mean, i.e. pushed down; missed candidates that follow the same last purchase in training: {100 * related[clean][~found[clean]].mean():.1f}%")
    for k, x in (("co-purchase", cf), ("LightGBM", lgbm)):
        low = (x < x.mean(1, keepdims=True)) & ~found
        print(f"  {k:12} {low[clean].sum(1).mean():4.1f} per group, of these {100 * related[clean][low[clean]].mean():.1f}%; among those above the mean {100 * related[clean][(~low & ~found)[clean]].mean():.1f}%")


if __name__ == "__main__":
    main()
