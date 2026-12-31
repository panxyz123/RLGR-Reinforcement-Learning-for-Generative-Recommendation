"""Does a ranker gain from knowing what the generative model thinks of each candidate? CPU only.

The ranker of the two-stage recommender has 14 features, all from traditional channels, so it cannot use the order that a
generative model puts its candidates in. Here rankers that differ in one feature are compared:
  A        the 14 traditional features
  A + X    the same plus the rank of the item in the top 500 of X, for X = SFT, GRPO (corrected labels, seed 1), S-DPO (random
           negatives, seed 1)
  control  the same plus the rank from a second SASRec, because any additional model may help a little

All rankers score the same candidates: the union of the top 500 of traditional retrieval, the three generative models and the
second SASRec. They are trained on the validation rows whose history is not in training, because none of the retrieval models
was fitted on those, and compared on test. Number of rounds: 5-fold cross-validation by user within validation, separately for
each ranker. Scores are averaged over 5 seeds of row and feature sampling.

Rules fixed on Dec 30, 2026, before the results existed, on test NDCG@10 with 95% intervals clustered by user:
  A + X above A and above the control   X has ranking information of its own, worth a ranker built for it
  A + X above A only                    the benefit of one more model of any kind
  A + X not above A                     the traditional features already cover it
  A + GRPO above A + SFT                post-training has value in front of a ranker, as a feature

Usage: python baselines/ranker_features.py [--repo <MiniOneRec>]
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import clustered, show  # noqa: E402
from baselines import channels as ch  # noqa: E402
from baselines.fifth_channel import CONTROL_SEED  # noqa: E402
from baselines.run_traditional import CHANNELS, FEATURES, SEEDS, Runner, rank_matrix  # noqa: E402
from rlgr_paths import DUMPS, REPO, TRADITIONAL  # noqa: E402

GENERATIVE = {"SFT": "sft_full", "GRPO": "grpo_own_seed1", "S-DPO": "sdpo_seed1"}
CONTROL = "second SASRec"
K, FAR = 500, 501  # rank given to items outside a model's top 500
HEAD, RANDOM, FOLDS, BAGS = 30, 100, 5, 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    r = Runner(SimpleNamespace(repo=a.repo, smoke=False, out=TRADITIONAL, eval_out=TRADITIONAL))
    with open(os.path.join(TRADITIONAL, "chosen.json")) as f:
        c = json.load(f)
    r.cf, r.content, r.sas, r.fusion = c["item_cf"], c["content"], c["sasrec"], c["fusion"]
    d = r.d
    pop, score = r.pop(d.train), r.fit(d.train, SEEDS[0])
    other = ch.train_sasrec(d.train, d.n_items, seed=CONTROL_SEED, **r.sas["NDCG@10"])
    models = [*GENERATIVE, CONTROL]

    def table(split):
        """Features of all candidates, row by row: (features, label, candidates per row, best rank in any source)."""
        part = getattr(d, split)
        hist, n = part["hist"], len(part["item"])
        s, ranks, extra, _ = score(hist)
        fused = r.fuse(ranks, r.fusion)
        fr = rank_matrix(fused, pop)
        rank = {}
        for name, tag in GENERATIVE.items():
            with np.load(os.path.join(DUMPS, f"topk_{tag}_{split}_{n}.npz")) as z:
                assert (z["target"] == part["target"]).all()
                m = np.full((n, d.n_sids), FAR, np.int32)
                np.put_along_axis(m, z["items"][:, :K].astype(int), np.arange(1, K + 1, dtype=np.int32)[None], 1)
                rank[name] = m
        rank[CONTROL] = np.minimum(rank_matrix(d.to_sids(ch.sasrec_scores(other, hist)), pop), FAR)
        best = np.minimum.reduce([np.minimum(fr, FAR), *rank.values()])
        at = np.nonzero(best <= K)  # sorted by row
        length = np.broadcast_to((hist < d.n_items).sum(1)[:, None], fr.shape)
        columns = [m for x in CHANNELS for m in (s[x], ranks[x])] + [fused, fr, extra["last_item_cf"], extra["last_content"], length, extra["bought_before"]]
        X = np.stack([m[at].astype(np.float32) for m in columns + [rank[m] for m in models]], 1)
        assert X.shape[1] == len(FEATURES) + len(models)
        return X, (at[1] == part["target"][at[0]]).astype(np.float32), np.bincount(at[0], minlength=n), best[at], at[0]

    seen = {tuple(h) for h in d.train["hist"].tolist()}
    X, y, size, best, row = table("valid")
    clean = np.array([tuple(h) not in seen for h in d.valid["hist"].tolist()])
    has = np.bincount(row, weights=y, minlength=len(size)) > 0
    rng = np.random.default_rng(0)
    # the target, everything that some source ranks in its first 30, and about 100 random others per row
    keep = (clean & has)[row] & ((y > 0) | (best <= HEAD) | (rng.random(len(y)) < RANDOM / size[row]))
    X, y, row = X[keep], y[keep], row[keep]
    print(f"training: {len(np.unique(row))} validation rows with the target among the candidates, {len(y) / len(np.unique(row)):.0f} candidates each")
    users = np.unique(d.valid["user"])
    fold = dict(zip(users, rng.permutation(len(users)) % FOLDS))
    fold = np.array([fold[u] for u in d.valid["user"]])[row]
    base = list(range(len(FEATURES)))
    sets = {"A": base, **{f"A + {m}": base + [len(FEATURES) + i] for i, m in enumerate(models)}}
    sets["A + all three"] = base + [len(FEATURES) + i for i in range(3)]
    param = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05, num_leaves=15, min_data_in_leaf=50, lambdarank_truncation_level=30,
                 bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, deterministic=True, force_row_wise=True, verbose=-1)
    data = lambda m, cols: lgb.Dataset(X[m][:, cols], y[m], group=np.unique(row[m], return_counts=True)[1])  # noqa: E731

    T, ty, tsize, _, trow = table("test")
    te, start = d.test, np.r_[0, np.cumsum(tsize)]
    found = np.bincount(trow, weights=ty, minlength=len(tsize)) > 0
    print(f"test: {tsize.mean():.0f} candidates per row, target among them in {100 * found.mean():.2f}%\n")
    final = {}
    for name, cols in sets.items():
        curves = []
        for k in range(FOLDS):
            log = {}
            tr = data(fold != k, cols)
            lgb.train({**param, "seed": 0}, tr, 400, [lgb.Dataset(X[fold == k][:, cols], y[fold == k], group=np.unique(row[fold == k], return_counts=True)[1], reference=tr)],
                      callbacks=[lgb.record_evaluation(log)])
            curves.append(log["valid_0"]["ndcg@10"])
        curve = np.mean(curves, 0)
        rounds = int(curve.argmax()) + 1
        p, gain = 0, np.zeros(len(cols))
        for seed in range(BAGS):
            m = lgb.train({**param, "seed": seed}, data(np.ones(len(y), bool), cols), rounds)
            p = p + m.predict(T[:, cols])
            gain += m.feature_importance("gain")
        rank = np.full(len(tsize), 10**6)
        for i in np.flatnonzero(found):
            q = p[start[i]:start[i + 1]]
            rank[i] = 1 + (q > q[ty[start[i]:start[i + 1]] > 0][0]).sum()
        final[name] = rank
        share = "".join(f", {(models)[c0 - len(FEATURES)]} {100 * g / gain.sum():.0f}% of the gain" for c0, g in zip(cols, gain) if c0 >= len(FEATURES))
        print(f"  {name:20} {rounds:3} rounds, cross-validated NDCG@10 {100 * curve.max():.2f}{share}", flush=True)

    f = {"NDCG@10": lambda x: np.where(x <= 10, 1 / np.log2(x + 1), 0), "hit@1": lambda x: (x <= 1).astype(float), "hit@10": lambda x: (x <= 10).astype(float)}
    print("\nTest")
    for name, x in final.items():
        print(f"  {name:20} " + "  ".join(f"{k} {100 * g(x).mean():5.2f}" for k, g in f.items()))
    ctl = f"A + {CONTROL}"
    diff = lambda x, y, k: clustered(f[k](final[x]) - f[k](final[y]), te["user"])  # noqa: E731
    print("\nDifferences")
    pairs = [(n, "A") for n in final if n != "A"] + [(f"A + {m}", ctl) for m in GENERATIVE] + [("A + all three", ctl)] + [("A + GRPO", "A + SFT"), ("A + S-DPO", "A + SFT"), ("A + GRPO", "A + S-DPO")]
    for x, z in pairs:
        print(f"  {x:18} minus {z:18} " + "  ".join(f"{k} {show(diff(x, z, k))}" for k in f))
    print("\nRules")
    for m in GENERATIVE:
        over_a, over_c = (v[0] > v[1] for v in (diff(f"A + {m}", "A", "NDCG@10"), diff(f"A + {m}", ctl, "NDCG@10")))
        print(f"  {m}: " + ("ranking information of its own" if over_a and over_c else "the benefit of one more model" if over_a else "covered by the traditional features"))
    v = diff("A + GRPO", "A + SFT", "NDCG@10")
    print(f"  GRPO as a feature is {'better than SFT' if v[0] > v[1] else 'worse than SFT' if v[0] < -v[1] else 'not clearly different from SFT'}")


if __name__ == "__main__":
    main()
