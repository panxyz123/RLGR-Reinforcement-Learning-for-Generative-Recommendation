# RLGR: Reinforcement Learning for Generative Recommendation

Improving GRPO post-training for generative recommenders on a single GPU: keep the gain at the top of the list while losing less recall at large K.

## Why this matters

A generative recommender writes the next item as a short sequence of Semantic ID (SID) tokens instead of scoring every item. In industry it often serves as the retrieval stage, passing hundreds of candidates to a downstream ranker, so large-K recall decides what the ranker can see.

[Better Rankers, Worse Retrievers](https://arxiv.org/pdf/2611.22838) shows that GRPO raises NDCG@10 but lowers hit@500. It compares models before and after training. This project asks three follow-up questions:

1. **When** during training does large-K recall start to fall?
2. **What does it cost**, measured in extra candidates and serving capacity?
3. **Which methods** recover the recall at the lowest cost?

## Highlights

- **Exact full-catalogue evaluation.** `eval_exact.py` scores every valid SID in one forward pass per batch, using a prefix tree and a 4D attention mask. hit@K is free of beam-pruning effects, so K = 500 can be compared across checkpoints.
- **Instrumented GRPO.** `run_grpo.py` wraps the upstream trainer without modifying it. It logs the zero-variance group fraction, KL to the SFT model, rollout and training time, and peak GPU memory at every step.
- **Pinned rollout sampling.** Recent `transformers` versions can silently replace rollout temperature and repetition penalty with the model's own defaults. The wrapper resets them to neutral values.

## Task

Given a user's purchase history, predict the next item.

| Component | Choice |
|---|---|
| Data | Amazon Reviews 2018, Office Products: 3,459 items, 38,924 training and 4,866 test sequences |
| Item IDs | MiniOneRec SIDs, 3 tokens per item, 3,444 unique |
| Model | Qwen2.5-0.5B (base) |
| Training | SFT, then GRPO with 16 constrained-beam candidates per prompt |
| Hardware | One 24 GB GPU |

| Metric | What it measures |
|---|---|
| hit@K | Share of users whose next item ranks in the top K |
| NDCG@10 | How close to the top the correct item ranks within the first 10 |
| Entropy | How widely the model spreads probability over the catalogue |
| Valid SID mass | Probability on real items when decoding is unconstrained |
| Equivalent candidates | Candidates the RL model needs to match SFT hit@500 |

## Roadmap

Status: `[x]` done, `[ ]` open. Each phase starts only after the previous exit criterion is met.

### P0: Setup and smoke tests

- [x] **P0-01** Pin the MiniOneRec commit and dependencies; one setup script for the GPU pod
- [x] **P0-02** Build the exact full-catalogue evaluator and check it against direct per-item scoring
- [x] **P0-03** Validate the evaluation pipeline on the official Office checkpoint (`s0_eval_official.sh`)
- [ ] **P0-04** SFT smoke test: loss drops, checkpoint saves and reloads (`s1_sft_smoke.sh`)
- [ ] **P0-05** GRPO smoke test: non-zero advantages, peak memory and seconds per step recorded (`s2_grpo_smoke.sh`)

**Exit:** all three scripts run end to end on the target GPU.

### P1: SFT baseline

- [ ] **P1-01** Train SFT on the full Office training set
- [ ] **P1-02** Evaluate on the full validation and test splits and freeze the protocol
- [ ] **P1-03** Check hit@16 as a proxy for how often GRPO groups will contain a hit; move to 1.5B if it is too low

**Exit:** hit@K is in the same range as published results.

### P2: GRPO training curves

- [ ] **P2-01** Add resume support if one epoch does not fit in a single GPU session
- [ ] **P2-02** Train GRPO for one epoch and save a checkpoint every 10%
- [ ] **P2-03** Plot hit@10, hit@500 and entropy over training steps
- [ ] **P2-04** Compute equivalent candidates for each checkpoint

**Exit:** the reward carries signal and the large-K recall drop is reproduced. Otherwise, analyze why.

### P3: Improvement methods

Established practices, applied first:

- [ ] **P3-01** Guardrail checkpoint selection: best hit@10 subject to a limit on hit@500 loss
- [ ] **P3-02** Candidate merging: half of the candidates from SFT, half from GRPO
- [ ] **P3-03** Weight interpolation between the SFT and GRPO models
- [ ] **P3-04** Stronger KL regularization toward the SFT model
- [ ] **P3-05** Ground-truth injection into each rollout group

Project-specific methods to explore:

- [ ] **P3-06** Reproduce out-of-rollout anchoring from Better Rankers as the reference method
- [ ] **P3-07** Co-occurrence-weighted negatives: reduce the penalty on candidates that similar users often buy next
- [ ] **P3-08** Ablate P3-07 against full penalty, no penalty, and random down-weighting at the same rate
- [ ] **P3-09** Compare all methods on a hit@10 vs hit@500 trade-off plot

**Exit:** at least one method shows a measured improvement over GRPO. Methods are selected on validation data only.

### P4: Serving cost and larger-scale validation

- [ ] **P4-01** Measure QPS under a p95 latency SLO at the beam width each model needs
- [ ] **P4-02** Extend to Qwen2.5-1.5B, the Industrial dataset and one dataset from another source
- [ ] **P4-03** Run three seeds with paired bootstrap confidence intervals

## Quick start

```bash
git clone https://github.com/panxyz123/RLGR-Reinforcement-Learning-for-Generative-Recommendation.git RLGR
cd RLGR
bash scripts/setup.sh
source scripts/env.sh
bash scripts/s0_eval_official.sh
bash scripts/s1_sft_smoke.sh
bash scripts/s2_grpo_smoke.sh
```

See [RUNBOOK.md](RUNBOOK.md) for pass conditions and troubleshooting.

| Path | Purpose |
|---|---|
| `eval_exact.py` | Exact hit@K, NDCG@10, entropy and valid SID mass |
| `run_grpo.py` | GRPO wrapper with per-step logging |
| `summarize_grpo.py` | Log summary and full-epoch time estimate |
| `scripts/` | Environment setup and smoke tests |

## Current status and limitations

- P0-03 is a pipeline check on 50 test users, not a benchmark: official beam search and exact scoring both gave hit@10 = 0.16, with no invalid SIDs. No training results are reported yet.
- Absolute numbers will not be directly comparable to Better Rankers, which uses Qwen2.5-1.5B-Instruct.
- 15 pairs of items share a SID in the released data. They are kept as is and counted as one SID.
- The evaluation prompt follows the official script, whose wording differs from the SFT training prompt.

## Acknowledgements

Built on [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) (Apache-2.0), which provides the data splits, SIDs, and SFT and GRPO training code. The upstream code is cloned at setup and not redistributed here.
