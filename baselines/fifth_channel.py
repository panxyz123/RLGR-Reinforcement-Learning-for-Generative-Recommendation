"""Is a generative model worth adding as a fifth retrieval channel? CPU, or GPU for SASRec if there is one.

The four traditional channels and their fusion weights are those chosen by run_traditional.py (results/traditional/chosen.json).
A fifth channel adds weight / (k + rank) for the items in its top 500, as the others do; duplicates merge, and the first 500
of the fused list are the candidates. So all lists have the same size, and only the source of the candidates changes.

Protocol, fixed on Dec 26, 2026 before any result existed
- The weight of the fifth channel is chosen on validation from 0, 0.25, 0.5, 1, 2; 0 means the channel is left out.
  Validation rows whose history occurs in training are left out: the upstream reward labels leaked some of their targets.
- Test is scored once, with the traditional part at seeds 42 and 1, averaged per sequence.
- Control: a second SASRec with another setting and seed as the fifth channel. Any extra model can add something; the
  generative model has to beat this to be useful as a different kind of source.
- Reading: five channels help if hit@500 minus four channels has a 95% interval (clustered by user) above 0.

--without content (fixed on Dec 28, 2026 before its result existed): leaves the text channel out of the traditional part, to test
whether text already covers what the generative model adds. The other fusion weights stay as chosen. Reading: the explanation
is supported if the hit@500 gain of S-DPO minus the gain of the control has an interval above 0; otherwise it is dropped.

Needs results/dumps/topk_<tag>_{valid,test}_4866.npz from eval/dump_topk.py (scripts/s6_fifth_channel.sh).
Usage: python baselines/fifth_channel.py sft_full grpo_own_seed1 sdpo_seed1 [--without content]
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import clustered, show  # noqa: E402
from baselines import channels as ch  # noqa: E402
from baselines.run_traditional import CHANNELS, K, SEEDS, Runner, rank_matrix, target_rank  # noqa: E402
from rlgr_paths import DUMPS, REPO, TRADITIONAL  # noqa: E402

WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0)
CONTROL_SEED = 7


def generative_ranks(tag, split, d):
    """(rows, SIDs) rank within the model's top 500, infinity outside."""
    with np.load(os.path.join(DUMPS, f"topk_{tag}_{split}_{len(getattr(d, split)['item'])}.npz")) as z:
        items, target, sids = z["items"].astype(int), z["target"], z["sids"]
    assert len(sids) == d.n_sids and (target == getattr(d, split)["target"]).all(), "rows or SIDs in a different order"
    out = np.full((len(items), d.n_sids), np.inf, np.float32)
    np.put_along_axis(out, items[:, :K], np.arange(1, K + 1, dtype=np.float32)[None], 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--without", choices=CHANNELS, help="traditional channel to leave out")
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--traditional", default=TRADITIONAL)
    a = ap.parse_args()
    r = Runner(SimpleNamespace(repo=a.repo, smoke=False, out=a.traditional, eval_out=a.traditional))
    with open(os.path.join(a.traditional, "chosen.json")) as f:
        c = json.load(f)
    r.cf, r.content, r.sas, r.fusion = c["item_cf"], c["content"], c["sasrec"], dict(c["fusion"])
    if a.without:
        r.fusion[a.without] = 0.0
    traditional = "four channels" if not a.without else f"three channels (no {a.without})"
    d, k = r.d, r.fusion["k"]
    pop = r.pop(d.train)

    four = {}
    for seed in SEEDS:
        score = r.fit(d.train, seed)
        for split in ("valid", "test"):
            four[seed, split] = Runner.fuse(score(getattr(d, split)["hist"])[1], r.fusion)
    other = ch.train_sasrec(d.train, d.n_items, seed=CONTROL_SEED, **r.sas["NDCG@10"])
    fifth = {t: {s: generative_ranks(t, s, d) for s in ("valid", "test")} for t in a.tags}
    fifth["control: second SASRec"] = {}
    for s in ("valid", "test"):
        m = rank_matrix(d.to_sids(ch.sasrec_scores(other, getattr(d, s)["hist"])), pop).astype(np.float32)
        fifth["control: second SASRec"][s] = np.where(m <= K, m, np.inf)

    seen = {tuple(h) for h in d.train["hist"].tolist()}
    clean = np.array([tuple(h) not in seen for h in d.valid["hist"].tolist()])
    print(f"weights chosen on {clean.sum()} of {len(clean)} validation rows (history not in training)")
    rank = lambda base, extra, w, split: target_rank(base + (w / (k + extra) if w else 0), pop, getattr(d, split))  # noqa: E731
    user = d.test["user"]
    base = {s: rank(four[s, "test"], None, 0, "test") for s in SEEDS}
    hits = lambda rs, n: np.mean([x <= n for x in rs], axis=0)  # noqa: E731
    print(f"\ntest, {len(user)} sequences\n  {traditional}: " + "  ".join(f"hit@{n} {100 * hits(base.values(), n).mean():.2f}" for n in (100, K)))
    gain = {}
    for name, m in fifth.items():
        table = {w: 100 * float((rank(four[SEEDS[0], "valid"], m["valid"], w, "valid")[clean] <= K).mean()) for w in WEIGHTS}
        w = max(table, key=table.get)  # the smallest weight wins a tie
        new = {s: rank(four[s, "test"], m["test"], w, "test") for s in SEEDS}
        gain[name] = hits(new.values(), K) - hits(base.values(), K)
        shared = np.mean([(np.isfinite(m["test"]) & (rank_matrix(four[s, "test"], pop) <= K)).sum(1).mean() for s in SEEDS])
        print(f"\n  + {name}: weight {w}  (validation hit@500: " + ", ".join(f"{x} {v:.2f}" for x, v in table.items()) + ")")
        print(f"    its top 500 shares {shared:.0f} items with the traditional 500; alone: hit@500 {100 * np.isfinite(m['test'][np.arange(len(user)), d.test['target']]).mean():.2f}")
        for n in (100, K):
            x = hits(new.values(), n)
            print(f"    hit@{n} {100 * x.mean():.2f}, minus {traditional} {show(clustered(x - hits(base.values(), n), user))}")
        won, lost = (np.mean([(p > K) & (q <= K) for p, q in pair]) for pair in (
            [(base[s], new[s]) for s in SEEDS], [(new[s], base[s]) for s in SEEDS]))
        print(f"    targets gained {100 * won:.2f}%, lost {100 * lost:.2f}%")
    print("\nhit@500 gain minus the gain of the control")
    for t in a.tags:
        print(f"  {t}: {show(clustered(gain[t] - gain['control: second SASRec'], user))}")


if __name__ == "__main__":
    main()
