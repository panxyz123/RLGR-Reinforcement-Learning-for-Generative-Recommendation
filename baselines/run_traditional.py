"""Two-stage traditional recommender on the same data as the generative models: retrieval channels, then a ranker.

Retrieval  item-to-item collaborative filtering, SASRec, text similarity and popularity, fused by weighted reciprocal rank;
           the first 500 SIDs are the candidates (decides hit@500).
Ranking    LightGBM LambdaRank reorders the 500 (decides NDCG@10).

Protocol
- Training uses the training split only. Every choice (hyperparameters, stopping epochs, fusion weights, ranker) is made on
  validation. The test split is scored once, at the end, for the chosen setting.
- The ranker never sees a retrieval model that was trained on the row it ranks: training users are split into 5 folds, and
  the candidates of each fold come from channels fitted on the other 4.
- Neural parts are trained with seeds 42 and 1, like the GRPO runs. Choices are made with seed 42 and reused for seed 1.

Every setting tried is appended to results/traditional/tuning.jsonl, and settings found there are not run again, so an
interrupted run can simply be started again. Final ranks go to results/eval/ in the format of eval_exact.py.

Usage: python baselines/run_traditional.py            (scripts/s5_traditional.sh)
       python baselines/run_traditional.py --smoke    code check on a few rows into a temporary folder; numbers mean nothing
"""
import argparse
import itertools
import json
import os
import sys
import tempfile
import time

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines import channels as ch  # noqa: E402
from rlgr_paths import EVAL, REPO, TRADITIONAL  # noqa: E402

K, FOLDS, SEEDS = 500, 5, (42, 1)
CHANNELS = ("item_cf", "sasrec", "content", "popular")
FEATURES = [f"{c}_{x}" for c in CHANNELS for x in ("score", "rank")] + [
    "fused_score", "fused_rank", "last_item_cf", "last_content", "history_length", "bought_before"]


def ndcg10(rank):
    return float(np.where(rank <= 10, 1 / np.log2(rank + 1), 0).mean())


def hit(rank, k):
    return float((rank <= k).mean())


def rank_matrix(scores, pop):
    """Rank of every SID in every row, 1 = best. Ties go to the more popular SID."""
    by_pop = np.argsort(-pop, kind="stable")
    order = by_pop[np.argsort(-scores[:, by_pop], axis=1, kind="stable")]
    ranks = np.empty(scores.shape, np.int32)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(1, scores.shape[1] + 1, dtype=np.int32), scores.shape), axis=1)
    return ranks


def target_rank(scores, pop, split):
    """The same as of_target(rank_matrix(scores, pop), split) without sorting."""
    rows, t = np.arange(len(scores)), split["target"]
    place = np.empty(len(pop), np.int64)
    place[np.argsort(-pop, kind="stable")] = np.arange(len(pop))
    mine = scores[rows, t][:, None]
    return 1 + (scores > mine).sum(1) + ((scores == mine) & (place < place[t][:, None])).sum(1)


def of_target(matrix, split):
    return matrix[np.arange(len(matrix)), split["target"]]


class Runner:
    def __init__(self, a):
        self.a, self.d = a, ch.Data(a.repo)
        if a.smoke:
            for s, n in (("train", 3000), ("valid", 300), ("test", 300)):
                setattr(self.d, s, {k: v[:n] for k, v in getattr(self.d, s).items()})
        os.makedirs(a.out, exist_ok=True)
        os.makedirs(a.eval_out, exist_ok=True)
        self.path, self.done = os.path.join(a.out, "tuning.jsonl"), {}
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.done = {(r["part"], json.dumps(r["setting"], sort_keys=True)): r["valid"] for r in map(json.loads, f)}

    def tune(self, part, grid, run, key):
        """Best setting by the validation metric key; every result is stored as soon as it is known."""
        results = []
        for setting in grid:
            k = (part, json.dumps(setting, sort_keys=True))
            if k not in self.done:
                t = time.time()
                self.done[k] = run(**setting)
                with open(self.path, "a") as f:
                    f.write(json.dumps({"part": part, "setting": setting, "valid": self.done[k], "seconds": round(time.time() - t, 1)}) + "\n")
                print(f"[{part}] {setting} {self.done[k]} ({time.time() - t:.0f} s)", flush=True)
            results.append((self.done[k][key], setting, self.done[k]))
        best = max(results, key=lambda r: r[0])
        print(f"[{part}] chosen by {key}: {best[1]} {best[2]}", flush=True)
        return best[1], best[2]

    def pop(self, train):
        return np.bincount(train["target"], minlength=self.d.n_sids).astype(np.float32)

    # Retrieval channels

    def choose_channels(self):
        d, tr, va = self.d, self.d.train, self.d.valid
        pop = self.pop(tr)

        def measure(scores):
            r = target_rank(d.to_sids(scores), pop, va)
            return {"hit@500": hit(r, K), "NDCG@10": ndcg10(r)}

        grid = [dict(decay=x, damp=y, backward=z) for x in (0.5, 0.8, 1.0) for y in (0.0, 0.25, 0.5) for z in (0.0, 0.5, 1.0)]
        self.cf, _ = self.tune("item_cf", grid, lambda **s: measure(
            ch.decayed(va["hist"], d.n_items, s["decay"]) @ ch.item_cf(tr, d.n_items, **s)), "hit@500")
        self.content, _ = self.tune("content", [dict(decay=x) for x in (0.3, 0.5, 0.8, 1.0)], lambda decay: measure(
            ch.decayed(va["hist"], d.n_items, decay) @ d.emb @ d.emb.T), "hit@500")

        def sasrec(dim, dropout, lr):
            best = {"hit@500": 0.0, "NDCG@10": 0.0, "epoch_hit@500": 0, "epoch_NDCG@10": 0}

            def on_epoch(epoch, model):
                m = measure(ch.sasrec_scores(model, va["hist"]))
                for k in m:
                    if m[k] > best[k]:
                        best[k], best[f"epoch_{k}"] = m[k], epoch
                return epoch - max(best["epoch_hit@500"], best["epoch_NDCG@10"]) >= 10

            ch.train_sasrec(tr, d.n_items, dim, dropout, lr, SEEDS[0], 3 if self.a.smoke else 200, on_epoch)
            return best

        grid = [dict(dim=x, dropout=y, lr=z) for x in (64, 128) for y in (0.2, 0.5) for z in (1e-3, 3e-4)]
        self.sas = {}
        for key in ("hit@500", "NDCG@10"):  # one model as a retrieval channel, one as a single-model baseline
            s, r = self.tune("sasrec", grid[:2] if self.a.smoke else grid, sasrec, key)
            self.sas[key] = dict(s, epochs=r[f"epoch_{key}"])

    def fit(self, train, seed):
        """Channels fitted on the given training rows; returns history -> per-channel SID scores."""
        d, n = self.d, self.d.n_items
        cf, model = ch.item_cf(train, n, **self.cf), ch.train_sasrec(train, n, seed=seed, **self.sas["hit@500"])
        pop_item, pop = ch.popularity(train, n), self.pop(train)

        def score(hist):
            w = ch.decayed(hist, n, self.content["decay"])
            last = np.eye(n, dtype=np.float32)[hist[:, -1]]
            s = {"item_cf": ch.decayed(hist, n, self.cf["decay"]) @ cf, "sasrec": ch.sasrec_scores(model, hist),
                 "content": w @ d.emb @ d.emb.T, "popular": np.broadcast_to(np.log1p(pop_item), (len(hist), n))}
            extra = {"last_item_cf": last @ cf, "last_content": last @ d.emb @ d.emb.T,
                     "bought_before": (ch.decayed(hist, n, 1.0) > 0).astype(np.float32)}
            s, extra = ({k: d.to_sids(v) for k, v in x.items()} for x in (s, extra))
            return s, {c: rank_matrix(s[c], pop) for c in CHANNELS}, extra, pop
        return score

    # Fusion

    def choose_fusion(self, scored):
        _, ranks, _, pop = scored
        w = (0.0, 0.25, 0.5, 1.0)
        grid = [dict(k=k, item_cf=x, sasrec=1.0, content=y, popular=z) for k in (10, 60) for x, y, z in itertools.product(w, w, w)]

        def measure(**s):
            r = target_rank(self.fuse(ranks, s), pop, self.d.valid)
            return {"hit@500": hit(r, K), "NDCG@10": ndcg10(r)}
        self.fusion, _ = self.tune("fusion", grid[:4] if self.a.smoke else grid, measure, "hit@500")

    @staticmethod
    def fuse(ranks, s):
        return sum(s[c] / (s["k"] + ranks[c].astype(np.float32)) for c in CHANNELS if s[c] > 0)

    # Ranking

    def candidates(self, scored, hist):
        """Top 500 per row by fused rank, their features (rows, 500, features), and the fused rank of every SID."""
        s, ranks, extra, pop = scored
        fused = self.fuse(ranks, self.fusion)
        fr = rank_matrix(fused, pop)
        cand = np.argsort(fr, axis=1)[:, :K]
        take = lambda m: np.take_along_axis(m, cand, 1).astype(np.float32)  # noqa: E731
        cols = [take(m) for c in CHANNELS for m in (s[c], ranks[c])] + [
            take(fused), take(fr), take(extra["last_item_cf"]), take(extra["last_content"]),
            np.repeat((hist < self.d.n_items).sum(1)[:, None], K, 1).astype(np.float32), take(extra["bought_before"])]
        return cand, np.stack(cols, 2), fr

    def ranker_data(self, seed):
        """Out-of-fold training examples: the target, the first 50 other candidates and 100 random ones further down."""
        tr, rng = self.d.train, np.random.default_rng(seed)
        users = np.unique(tr["user"])
        fold_of = dict(zip(users, rng.permutation(len(users)) % FOLDS))
        fold = np.array([fold_of[u] for u in tr["user"]])
        X, y, groups = [], [], []
        for f in range(FOLDS):
            part = {k: v[fold == f] for k, v in tr.items()}
            score = self.fit({k: v[fold != f] for k, v in tr.items()}, seed)
            found = 0
            for i in range(0, len(part["item"]), 1000):  # in blocks, to limit memory
                block = {k: v[i:i + 1000] for k, v in part.items()}
                cand, feats, _ = self.candidates(score(block["hist"]), block["hist"])
                for row, target in enumerate(block["target"]):
                    pos = np.flatnonzero(cand[row] == target)
                    if not len(pos):
                        continue
                    other = np.delete(np.arange(K), pos)
                    pick = np.concatenate([pos, other[:50], rng.choice(other[50:], 100, replace=False)])
                    X.append(feats[row, pick])
                    y.append(np.eye(1, len(pick))[0])
                    groups.append(len(pick))
                    found += 1
            print(f"[ranker data] seed {seed} fold {f + 1}/{FOLDS}: target among the candidates in {found} of {len(part['item'])} rows", flush=True)
        return np.concatenate(X), np.concatenate(y), groups

    def train_ranker(self, data, seed, valid, leaves, min_leaf, rounds=None):
        X, y, groups = data
        p = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05, num_leaves=leaves,
                 min_data_in_leaf=min_leaf, lambdarank_truncation_level=30, seed=seed, deterministic=True, force_row_wise=True, verbose=-1)
        train = lgb.Dataset(X, y, group=groups, feature_name=FEATURES)
        if rounds:
            return lgb.train(p, train, rounds)
        cand, feats, _ = valid
        label = cand == self.d.valid["target"][:, None]
        keep = label.any(1)
        ev = lgb.Dataset(feats[keep].reshape(-1, len(FEATURES)), label[keep].reshape(-1), group=[K] * int(keep.sum()), reference=train)
        return lgb.train(p, train, 5 if self.a.smoke else 1000, [ev], callbacks=[lgb.early_stopping(50, verbose=False)])

    @staticmethod
    def final_rank(model, split, cand, feats, fused_rank):
        """Rank of the target after reranking; a target outside the 500 keeps its retrieval rank, above 500."""
        rank = of_target(fused_rank, split).astype(np.int64)
        if model is None:
            return rank
        s = model.predict(feats.reshape(-1, feats.shape[2])).reshape(cand.shape)
        new = np.empty(cand.shape, np.int64)
        np.put_along_axis(new, np.argsort(-s, axis=1, kind="stable"), np.arange(1, K + 1)[None], 1)
        where = cand == split["target"][:, None]
        return np.where(where.any(1), (new * where).sum(1), rank)

    def run(self):
        d, t0 = self.d, time.time()
        self.choose_channels()
        ranker = None
        for seed in SEEDS:
            suffix = "" if seed == SEEDS[0] else f"_seed{seed}"
            score = self.fit(d.train, seed)
            scored = score(d.valid["hist"])
            if seed == SEEDS[0]:
                self.choose_fusion(scored)
            valid, data = self.candidates(scored, d.valid["hist"]), self.ranker_data(seed)
            if seed == SEEDS[0]:
                def measure(leaves, min_leaf):
                    m = self.train_ranker(data, seed, valid, leaves, min_leaf) if leaves else None
                    return {"NDCG@10": ndcg10(self.final_rank(m, d.valid, *valid)), "rounds": m.best_iteration if m else 0}
                grid = [dict(leaves=0, min_leaf=0)] + [dict(leaves=x, min_leaf=y) for x in (15, 63) for y in (50, 200)]
                setting, r = self.tune("ranker", grid, measure, "NDCG@10")  # leaves=0: no ranker, keep the fused order
                ranker = dict(setting, rounds=r["rounds"])
            model = self.train_ranker(data, seed, None, **ranker) if ranker["leaves"] else None
            if model:
                gain = dict(zip(FEATURES, model.feature_importance("gain").round(1).tolist()))
                with open(os.path.join(self.a.out, f"ranker_gain{suffix}.json"), "w") as f:
                    json.dump(gain, f, indent=1)

            # Test, once per seed, with everything fixed above
            scored = score(d.test["hist"])
            test = self.candidates(scored, d.test["hist"])
            self.save(f"trad_two_stage{suffix}", self.final_rank(model, d.test, *test))
            self.save(f"trad_recall{suffix}", of_target(test[2], d.test))
            for c in CHANNELS:
                if c == "sasrec" or not suffix:  # the other channels do not depend on the seed
                    self.save(f"trad_channel_{c}{suffix if c == 'sasrec' else ''}", of_target(scored[1][c], d.test))
            alone = ch.train_sasrec(d.train, d.n_items, seed=seed, **self.sas["NDCG@10"])
            self.save(f"sasrec{suffix}", target_rank(d.to_sids(ch.sasrec_scores(alone, d.test["hist"])), self.pop(d.train), d.test))
        with open(os.path.join(self.a.out, "chosen.json"), "w") as f:
            json.dump({"item_cf": self.cf, "content": self.content, "sasrec": self.sas, "fusion": self.fusion, "ranker": ranker,
                       "device": ch.device(), "minutes": round((time.time() - t0) / 60, 1)}, f, indent=1)
        print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)

    def save(self, tag, rank):
        rank = np.asarray(rank, np.int64)
        np.savez_compressed(os.path.join(self.a.eval_out, f"ranks_{tag}_test_{len(rank)}.npz"), rank=rank, entropy=np.full(len(rank), np.nan))
        print(f"[test] {tag}: saved" + ("" if self.a.smoke else f", NDCG@10 {100 * ndcg10(rank):.2f}, hit@10 {100 * hit(rank, 10):.2f}, "
              f"hit@100 {100 * hit(rank, 100):.2f}, hit@500 {100 * hit(rank, 500):.2f}"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default=TRADITIONAL)
    ap.add_argument("--eval_out", default=EVAL)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.out = a.eval_out = tempfile.mkdtemp()
        print("smoke test into", a.out)
    Runner(a).run()
