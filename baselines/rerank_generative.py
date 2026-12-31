"""Which post-training serves a pipeline with a ranker best? The same LightGBM ranker reorders the candidates of each model.

Every model supplies its own top K items per test row; the ranker of the two-stage recommender (fitted on training rows with the
settings of chosen.json) puts them in order. Its features come from the traditional channels, not from the generative model, so
the models differ only in which items they retrieve. Seed 42 of the ranker.

Rule fixed on Dec 30, 2026, before the results existed, at K = 500 on NDCG@10: S-DPO minus corrected-label GRPO above 0 (95%
interval clustered by user) means that S-DPO is the better post-training in front of a ranker. No clear difference means that
its extra recall does not reach the final list. K = 50 and 100 are reported in addition, as are the models' own orders.

Usage: python baselines/rerank_generative.py [--repo <MiniOneRec>]
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import clustered, show  # noqa: E402
from analysis.plot_curves import load  # noqa: E402
from baselines.run_traditional import CHANNELS, SEEDS, Runner, rank_matrix  # noqa: E402
from rlgr_paths import DUMPS, REPO, TRADITIONAL  # noqa: E402

MODELS = {"SFT": "sft_full", "GRPO": "grpo_own_seed1", "S-DPO": "sdpo_seed1"}
KS = (500, 100, 50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    r = Runner(SimpleNamespace(repo=a.repo, smoke=False, out=TRADITIONAL, eval_out=TRADITIONAL))
    with open(os.path.join(TRADITIONAL, "chosen.json")) as f:
        c = json.load(f)
    r.cf, r.content, r.sas, r.fusion = c["item_cf"], c["content"], c["sasrec"], c["fusion"]
    d, te = r.d, r.d.test
    pop, hist, target = r.pop(d.train), te["hist"], te["target"]
    model = r.train_ranker(r.ranker_data(SEEDS[0]), SEEDS[0], None, **c["ranker"])
    scored = r.fit(d.train, SEEDS[0])(hist)
    s, ranks, extra, _ = scored
    fused = r.fuse(ranks, r.fusion)
    fr = rank_matrix(fused, pop)

    def features(cand):  # the features of Runner.candidates, for any candidates
        take = lambda m: np.take_along_axis(m, cand, 1).astype(np.float32)  # noqa: E731
        return np.stack([take(m) for x in CHANNELS for m in (s[x], ranks[x])] + [
            take(fused), take(fr), take(extra["last_item_cf"]), take(extra["last_content"]),
            np.repeat((hist < d.n_items).sum(1)[:, None], cand.shape[1], 1).astype(np.float32), take(extra["bought_before"])], 2)

    trad, feats, _ = r.candidates(scored, hist)
    assert np.array_equal(features(trad), feats)
    cands = {"traditional retrieval": trad}
    for name, tag in MODELS.items():
        with np.load(os.path.join(DUMPS, f"topk_{tag}_test_{len(target)}.npz")) as z:
            assert (z["target"] == target).all()
            cands[name] = z["items"][:, :500].astype(int)
    score = {n: model.predict(features(x).reshape(-1, feats.shape[2])).reshape(x.shape) for n, x in cands.items()}

    f = {"NDCG@10": lambda x: np.where(x <= 10, 1 / np.log2(x + 1), 0), "hit@1": lambda x: (x <= 1).astype(float), "hit@10": lambda x: (x <= 10).astype(float)}
    user, final = te["user"], {}
    for k in KS:
        print(f"\nTop {k} of each model, reordered by the ranker")
        for n, x in cands.items():
            hit = x[:, :k] == target[:, None]
            place = np.argsort(np.argsort(-score[n][:, :k], axis=1, kind="stable"), axis=1) + 1
            final[n, k] = np.where(hit.any(1), (place * hit).sum(1), 10**6)
            print(f"  {n:22} target retrieved {100 * hit.any(1).mean():5.2f}   " + "  ".join(f"{m} {100 * g(final[n, k]).mean():5.2f}" for m, g in f.items()))
        for x, y in (("S-DPO", "GRPO"), ("S-DPO", "SFT"), ("GRPO", "SFT"), ("S-DPO", "traditional retrieval")):
            print(f"    {x} minus {y:22}" + "  ".join(f"{m} {show(clustered(g(final[x, k]) - g(final[y, k]), user))}" for m, g in f.items()))
    m, e = clustered(f["NDCG@10"](final["S-DPO", 500]) - f["NDCG@10"](final["GRPO", 500]), user)
    print(f"\nrule: {'S-DPO is better in front of a ranker' if m > e else 'GRPO is better in front of a ranker' if m < -e else 'no clear difference'}")
    print("\nOwn order of each model, without a ranker")
    for n, tag in MODELS.items():
        x = load(tag if tag == "sft_full" else tag + "_s1728", "test")[0]
        print(f"  {n:22} " + "  ".join(f"{m} {100 * g(x).mean():5.2f}" for m, g in f.items()))
        print("    with the ranker (K = 500) minus own order  " + "  ".join(f"{m} {show(clustered(g(final[n, 500]) - g(x), user))}" for m, g in f.items()))


if __name__ == "__main__":
    main()
