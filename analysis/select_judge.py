"""Which light model may give partial credit in the GRPO reward? CPU only, validation data only, no GRPO training.

A judge scores candidates that miss the target. It is useful only if it knows something the SFT model does not. Judges are
fitted on the training rows with the settings already chosen for the traditional recommender (results/traditional/chosen.json,
themselves chosen on validation, a small advantage for the judges).

Definitions and rule fixed on Dec 29, 2026, before the results existed.
  rows     validation rows whose history is not in training, with the target among the top 16 of the SFT model
  win      share of the 15 other candidates that a judge scores below the target (ties count half); 50% is chance
  rule     a judge qualifies if its win minus that of the SFT order has a 95% interval above 0. Among those that qualify take
           the best; if co-purchase is not significantly worse than the best, take co-purchase, the lightest. If none
           qualifies, GRPO is not trained with a judge.
Reported in addition, not part of the rule: with approval meaning that a candidate is in the judge's top 20 of the whole
catalogue, how often targets and other candidates are approved, how many groups would carry a signal, and the popularity of
approved misses against that of real purchases.

Usage: python analysis/select_judge.py [--repo <MiniOneRec>]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.analyze_dynamics import BINS, clustered, show  # noqa: E402
from baselines import channels as ch  # noqa: E402
from baselines.run_traditional import rank_matrix  # noqa: E402
from rlgr_paths import DUMPS, REPO, TRADITIONAL  # noqa: E402

G, TOP = 16, 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    with open(os.path.join(TRADITIONAL, "chosen.json")) as f:
        c = json.load(f)
    d = ch.Data(a.repo)
    n, hist, pop = d.n_items, d.valid["hist"], np.bincount(d.train["target"], minlength=d.n_sids)
    with np.load(os.path.join(DUMPS, "topk_sft_full_valid_4866.npz")) as z:
        items, target = z["items"][:, :G].astype(int), z["target"].astype(int)
    assert (target == d.valid["target"]).all()
    seen = {tuple(h) for h in d.train["hist"].tolist()}
    clean = np.array([tuple(h) not in seen for h in hist.tolist()])
    exact = items == target[:, None]
    use = clean & exact.any(1)
    user = d.valid["user"]
    print(f"{clean.sum()} validation rows with a history not in training; {use.sum()} have the target in the SFT top {G}")

    cf = lambda **s: ch.decayed(hist, n, s["decay"]) @ ch.item_cf(d.train, n, **s)  # noqa: E731
    judges = {
        "co-purchase": cf(**c["item_cf"]),
        "co-purchase, popularity damped": cf(**{**c["item_cf"], "damp": 0.5}),
        "SASRec": ch.sasrec_scores(ch.train_sasrec(d.train, n, seed=42, **c["sasrec"]["NDCG@10"]), hist),
        "text similarity": ch.decayed(hist, n, c["content"]["decay"]) @ d.emb @ d.emb.T,
    }
    judges = {k: d.to_sids(v) for k, v in judges.items()}

    def win(score):  # (rows, G) scores of the candidates
        t = (score * exact).sum(1, keepdims=True)  # the target's score; only read where the target is a candidate
        return ((score < t) + 0.5 * (score == t) * ~exact).sum(1) / (G - 1)

    order = win(np.broadcast_to(-np.arange(G, dtype=float), items.shape))
    wins = {k: win(np.take_along_axis(v, items, 1).astype(float)) for k, v in judges.items()}
    print(f"\nWin of the target over the 15 other candidates\n  {'SFT order':32} {100 * order[use].mean():5.1f}")
    ok = []
    for k, w in wins.items():
        m, e = clustered(w - order, user, use)
        ok += [k] if m > e else []
        print(f"  {k:32} {100 * w[use].mean():5.1f}   minus SFT order {show((m, e))}  {'qualifies' if m > e else 'does not qualify'}")
    if ok:
        best = max(ok, key=lambda k: wins[k][use].mean())
        light = "co-purchase"
        if best != light and light in ok:
            m, e = clustered(wins[best] - wins[light], user, use)
            print(f"  {best} minus {light} {show((m, e))}")
            best = best if m > e else light
        print(f"  rule: {best}")
    else:
        print("  rule: no judge qualifies")

    group = np.searchsorted([hi for _, _, hi, _ in BINS], np.arange(pop.max() + 1))[pop]  # popularity group of every SID
    mix = lambda x: " / ".join(f"{100 * (x == g).mean():.0f}" for g in range(len(BINS)))  # noqa: E731
    print(f"\nApproval: in the judge's top {TOP} of {d.n_sids}")
    print(f"  groups with a signal from the exact target only: {100 * exact[clean].any(1).mean():.1f}%")
    print(f"  popularity rare / mid / popular of real purchases {mix(group[target[clean]])}, of all missed candidates {mix(group[items[clean]][~exact[clean]])}")
    for k, v in judges.items():
        yes = np.take_along_axis(rank_matrix(v, pop.astype(np.float32)), items, 1) <= TOP
        miss, some = yes & ~exact, yes.any(1) & ~yes.all(1)
        print(f"  {k:32} targets approved {100 * yes[use][exact[use]].mean():5.1f}%, other candidates {100 * yes[use][~exact[use]].mean():5.1f}%;  "
              f"approved misses per group {miss[clean].sum(1).mean():4.1f};  groups with a signal {100 * (exact.any(1) | some)[clean].mean():5.1f}%;  "
              f"popularity {mix(group[items[clean]][miss[clean]])}")


if __name__ == "__main__":
    main()
