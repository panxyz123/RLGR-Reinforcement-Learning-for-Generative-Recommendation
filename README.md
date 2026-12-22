# RLGR: Reinforcement Learning for Generative Recommendation

Improving GRPO post-training for generative recommenders on a single GPU: keep the gain at the top of the list while losing less recall at large K.

## Why this matters

A generative recommender writes the next item as a short sequence of Semantic ID (SID) tokens instead of scoring every item. In industry it often serves as the retrieval stage, passing hundreds of candidates to a downstream ranker, so large-K recall decides what the ranker can see.

[Better Rankers, Worse Retrievers](https://arxiv.org/pdf/2611.22838) shows that GRPO raises NDCG@10 but lowers hit@500. It compares models before and after training. This project asks three follow-up questions:

1. **When** during training does large-K recall start to fall?
2. **What does it cost**, measured in extra candidates and serving capacity?
3. **Which methods** recover the recall at the lowest cost?

## Highlights

- **Exact full-catalogue evaluation.** `eval/eval_exact.py` scores every valid SID in one forward pass per batch, using a prefix tree and a 4D attention mask. hit@K is free of beam-pruning effects, so K = 500 can be compared across checkpoints.
- **Shared-prompt GRPO.** All 16 candidates of a user share one prompt. The wrapper processes it once per group instead of 16 times, with the same loss and gradients as upstream.
- **Instrumented GRPO.** `train/run_grpo.py` wraps the upstream trainer without modifying it. It logs the zero-variance group fraction, KL to the SFT model, rollout and training time, and peak GPU memory at every step.
- **Pinned rollout sampling.** Recent `transformers` versions can silently replace rollout temperature and repetition penalty with the model's own defaults. The wrapper resets them to neutral values.

## Results so far

SFT baseline on the full Office test set (4,866 sequences from 2,024 users), scored over the full catalogue:

| Model | NDCG@10 | hit@10 | hit@100 | hit@500 | Entropy (nats) | Valid SID mass |
|---|---|---|---|---|---|---|
| SFT, Qwen2.5-0.5B (this repo) | 11.43 | 15.84 | 30.66 | 51.25 | 6.04 | 0.57 |
| SFT, Qwen2.5-1.5B-Instruct ([published](https://arxiv.org/pdf/2611.22838)) | 11.59 | 15.97 | | 52.84 | 6.0 | |

Accuracy values are percentages. Our SFT row is one seed; the published row is a mean of three.

One epoch of GRPO from this baseline, change in percentage points on the test split (95% paired interval). Two seeds, otherwise identical:

| | NDCG@10 | hit@10 | hit@100 | hit@500 | Candidates to match SFT hit@500 |
|---|---|---|---|---|---|
| GRPO seed 42, step 346 | -0.29 ±0.30 | -0.82 ±0.53 | -1.87 ±0.71 | -1.73 ±0.85 | 543 |
| GRPO seed 42, end | +0.47 ±0.32 | +0.43 ±0.54 | -0.23 ±0.77 | -0.84 ±0.88 | 521 |
| GRPO seed 1, end | +0.84 ±0.38 | +0.72 ±0.62 | -1.81 ±0.87 | -3.23 ±1.00 | 595 |

- **NDCG@10 improves by 4% to 7% over SFT**, while 4% to 19% more candidates are needed to match SFT recall at 500.
- **Recall falls early in both seeds.** Seed 42 then recovers most of it; seed 1 does not (hit@500 -4.8 points at its lowest). The two seeds differ by 2.4 ±1.0 points in final hit@500, so a single run cannot resolve smaller effects.
- **GRPO steps take 67% less time** than with the upstream code on the same RTX A5000 (12.7 s to 4.2 s per step in short benchmarks).

![GRPO vs SFT over training](results/figures/curves_grpo_base.png)

### Where the change comes from

The small net change in hit@500 hides larger movements in opposite directions. Change at the end of training by popularity of the target item, on test (intervals clustered by user), for the two seeds. Validation is left out because part of it leaks into the RL reward (see [Reward labels](#reward-labels-in-the-upstream-rl-code)).

| Target item (training purchases) | Share of sequences | NDCG@10, seed 42 | NDCG@10, seed 1 | hit@500, seed 42 | hit@500, seed 1 |
|---|---|---|---|---|---|
| Popular (over 60) | 17% | +2.48 ±1.13 | +2.06 ±1.28 | +1.30 ±1.65 | -2.37 ±1.84 |
| Mid (6 to 60) | 56% | +0.06 ±0.42 | +0.68 ±0.48 | **-2.82 ±1.33** | **-5.92 ±1.58** |
| Rare (0 to 5) | 26% | +0.02 ±0.37 | +0.39 ±0.46 | **+1.94 ±1.57** | **+1.94 ±1.60** |

Consistent in both seeds: popular targets gain about 2 to 2.5 points of NDCG@10, mid-popularity targets lose recall (already by step 346: -3.5 and -3.7), and rare targets gain recall. The share of the NDCG@10 gain from popular targets varies between seeds (91% and 42%), as does their hit@500. The popularity groups were chosen after a first look at the data.

![Dynamics by popularity](results/figures/dynamics_grpo_base.png)

### Why: the reward pushes popularity groups in different directions

The top 16 of the SFT model on 2,000 training sequences approximates a GRPO rollout at step 0. Only groups with a hit produce advantages:

| Candidate (training purchases) | Share of the catalogue | Hit rate per slot | Share of penalties | Net advantage |
|---|---|---|---|---|
| Popular (over 60) | 2% | 10.0% | 29% | +485 |
| Mid (6 to 60) | 53% | 4.8% | 62% | -377 |
| Rare (0 to 5) | 45% | 3.3% | 9% | -108 |

- **Exposure moves the same way.** On the test split, popular items go from 34% to 42% of the top 10, and mid-popularity items from 59% to 52%.
- **Some penalties hit plausible items.** Another user bought 16% of the penalized items right after the same last item, against 2.4% for items drawn by popularity.

This matched the pattern of gains and losses, so we tested it with a control run that halves the penalty on misses (P2-11). Mid-popularity hit@500 did not recover (change vs standard GRPO at the end: -0.64 ±0.74 points), and overall metrics were unchanged within the intervals. With one seed per arm and seed-to-seed differences of about 2.4 points, this rules out a large effect only.

![Exposure and net advantage by popularity](results/figures/exposure_grpo_base.png)

### Where probability mass goes

Full item distributions of 1,000 test sequences (`eval/dump_logp.py`, `analysis/analyze_mass.py`), renormalized over valid SIDs:

| Items (training purchases) | Share of the catalogue | SFT | GRPO | Change | GRPO, half penalty |
|---|---|---|---|---|---|
| Popular (over 60) | 2% | 19.7% | 36.4% | +16.7 ±1.2 | +15.6 |
| Mid (6 to 60) | 53% | 62.7% | 52.5% | -10.2 ±1.1 | -9.6 |
| Rare (0 to 5) | 45% | 17.5% | 11.0% | -6.5 ±0.4 | -6.0 |

- **73 popular items nearly double their share of probability**, whatever the user actually buys next. The probability of mid and rare targets falls by about 2.8 times; popular targets are unchanged.
- **The shift is broad, not a few collapses.** Per sequence, about 1,200 items lose more than 10x probability and about 11 gain more than 10x. Mass in the model's own top 10 rises from 0.31 to 0.59.
- **Halving the penalty leaves the shift almost unchanged** (one seed each; seed variation of this measure is not yet measured), so it is unlikely to be driven by the penalty strength. A likely source is the positive push on popular hits, which takes mass from all other items; this is an inference, not yet tested directly.

### Is it reward hacking?

On the next-item task, a training sample (2,000 sequences) and held-out data move alike: hit@16 +1.3 ±1.0 points on training data, +0.6 on test. So the model is not exploiting the training prompts. The larger rise in the training reward log (+6.3 points in groups with a hit) does not come from this task; it comes from the auxiliary prompts, which are about 30% of RL prompts and are not evaluated. Exact hit@16 on 500 training prompts per type (`eval/eval_tasks.py`, 278 and 222 for the two item-text templates):

| RL prompt type | Share of RL prompts | SFT | GRPO | Change |
|---|---|---|---|---|
| Next item, SID history (the evaluated task) | 70% | 32.4 | 32.2 | -0.2 |
| Item title to SID | 12% (with descriptions) | 62.6 | 86.0 | +23.4 |
| Item description to SID | | 6.8 | 44.1 | +37.4 |
| Next item, title history | 18% | 8.8 | 22.4 | +13.6 |

Weighted by their shares, these changes predict a rise of about 5.8 points in groups with a hit, close to the 6.3 in the training log. **The training reward curve mostly tracks the auxiliary tasks**, so it says little about the task that is evaluated. This is not reward hacking: the auxiliary gains are real on those prompts. Whether they hold on held-out sequences is not measured.

### What the auxiliary prompts do: a control run

Same training with the next-item task only (P3-11, `MAIN_ONLY=1`), one pass over the same 38,924 next-item prompts (1,217 steps). Change vs standard GRPO at the end, on test, intervals clustered by user:

| Target item | NDCG@10 | hit@10 | hit@500 |
|---|---|---|---|
| All | +0.10 ±0.26 | +0.06 ±0.48 | **-0.84 ±0.81** |
| Rare (0 to 5) | -0.13 ±0.22 | -0.23 ±0.55 | **-2.49 ±1.40** |
| Mid (6 to 60) | +0.22 ±0.33 | +0.11 ±0.63 | +0.11 ±1.23 |
| Popular (over 60) | +0.08 ±0.99 | +0.36 ±1.63 | -1.42 ±1.22 |

- **The auxiliary prompts do not help the head, and may protect recall of rare items.** Without them, the rare-item hit@500 gain over SFT, present in both standard seeds, disappears; the difference (-2.49 ±1.40) is about the size of the seed-to-seed variation, so this needs a second seed. The item-text prompts cover every catalogue item once, whatever its popularity, which may counter the pull toward popular items; this is an inference.
- **They do not explain the mid-popularity loss**, which appears with or without them (-2.71 ±1.27 points vs SFT on test without them).
- **Without them the model drifts further, not less.** KL to SFT over the last 200 steps is 33.8 vs 21.4, and valid SID mass falls from 0.57 to 0.39 (0.62 with them). So the smaller number of steps does not explain the recall loss.
- Steps take 2.1 s instead of 4.0 s, because the title prompts are long.

### Reward labels in the upstream RL code

Two issues in how MiniOneRec `rl.py` maps a prompt to its target (code reading, sizes measured):

- **One target per history.** The reward looks up the target through a dict keyed by the purchase history, so rows with the same history keep only the last target written. 16.1% of training rows (6,265) are rewarded against another user's next item, and their own next item is penalized when sampled. Most of these histories are a single item bought by many users (up to 126), so this is normal data, not duplication.
- **Validation targets in the training reward.** The dict is also updated with the validation set, so 423 training histories take their target from validation (364 of them change). The 473 validation sequences with these histories gain +1.99 NDCG@10 vs +0.44 for the rest. Test is not affected.

Neither explains the mid-popularity recall loss. The mislabeled targets have the same popularity mix as all training rows (rare/mid/popular 14/64/22 vs 15/63/22), and only 104 test sequences have a history whose target the reward rewarded or penalized, with no hit@500 change. Most of the mid-popularity loss is on test sequences whose history never appears in training (-2.42 ±1.38). Where the history does appear but with other next items, mid-popularity targets lose more (-9.0 ±5.1, 188 sequences), consistent with the model locking onto the trained answers.

All runs so far share both issues, so comparisons between runs are fair. Results are reported on test.

### Rebalancing the learning signal does not restore recall (P3-10)

Popular targets get 41% of the next-item groups that carry a learning signal. To test whether this allocation causes the recall loss, a run weights each next-item group by (c + 1)^-0.5 of its target popularity c after group normalization (`POP=0.5`), which brings the popular share down to 19%, close to their share of prompts. It was stopped at step 975 of 1,728, once the outcome was clear. Test, change vs SFT at step 865:

| Run | NDCG@10 | Mid-popularity hit@500 | Popular NDCG@10 | KL to SFT |
|---|---|---|---|---|
| Standard GRPO, seed 42 | +0.17 | -2.89 | +2.47 | 18.7 |
| Standard GRPO, seed 1 | +0.56 | -5.48 | +1.65 | 24.5 |
| Popularity-weighted | +0.01 | -5.08 | **-2.01** | 11.2 |

- **The cost is clear:** popular-target NDCG@10 is 3.7 ±1.4 and 4.5 ±1.5 points below the two standard seeds, and the overall NDCG gain is gone.
- **The benefit does not appear:** mid-popularity hit@500 stays within the range of the standard seeds (+0.4 ±1.5 vs seed 1), although the model drifts half as far from SFT.

Lowering the weight of popular targets removes the head gain but does not bring mid-popularity recall back, so another cause is needed; the next section narrows it down. One seed, stopped early: this rules out a large benefit only.

### Where the tail reorders (P2-15)

Hit@500 depends on ranks, so mass moving to the head does not lower it by itself: the order of the tail has to change. `analysis/analyze_tail.py` looks at who fills the top 500 on test, per query:

| Slots in the top 500 | Rare | Mid | Popular |
|---|---|---|---|
| SFT | 99.9 | 364.5 | 35.6 |
| GRPO, seed 42 | 113.9 | 348.8 | 37.3 |
| GRPO, seed 1 | 127.0 | 339.9 | 33.2 |

- **Popular items do not displace mid-popularity items at 500.** They are only 3% of the items that enter. The slots go to rare items, and mid-popularity items also swap among themselves (seed 42: 210 mid targets drop out, 133 come in; seed 1: 310 and 148). In the top 10 popular items do take slots from mid ones, but NDCG@10 of mid targets does not fall.
- **The reordering is mostly at the first SID level.** Taking only the first-level probabilities from GRPO and the rest from SFT reproduces 83% and 87% of the slots that mid items lose (first 1,000 test rows, two seeds); the first two levels together give 93% and 95%.
- **GRPO concentrates on few first-level codes.** The effective number of first codes per query (exponential of the entropy, median) falls from 32 to 10 and 7. Items share first codes, so whole groups of items move together, whatever their own relevance.

This locates the loss; it does not prove a cause. Why the codes that move up hold more rare items, and whether keeping the first level closer to SFT restores recall, are open.

### Keeping both: candidate merging (P3-02)

Without further training, the GRPO model can fill the first k slots and the SFT model the rest, as two retrieval channels are merged in production (`analysis/candidate_merge.py`, from the top-500 lists on test). Change vs SFT:

| Candidates | NDCG@10, seed 42 | hit@100, seed 42 | hit@500, seed 42 | NDCG@10, seed 1 | hit@100, seed 1 | hit@500, seed 1 |
|---|---|---|---|---|---|---|
| GRPO alone | +0.47 ±0.32 | -0.23 ±0.77 | -0.84 ±0.88 | +0.84 ±0.38 | -1.81 ±0.87 | -3.23 ±1.00 |
| GRPO first 20, then SFT | +0.47 ±0.32 | +0.35 ±0.18 | +0.06 ±0.07 | +0.84 ±0.38 | +0.51 ±0.23 | +0.02 ±0.04 |
| GRPO first 50, then SFT | +0.47 ±0.32 | +0.68 ±0.40 | +0.10 ±0.13 | +0.84 ±0.38 | +0.58 ±0.48 | +0.04 ±0.11 |

The merged list keeps all of GRPO's NDCG@10 gain and is at least as good as SFT on recall, in both seeds and for every k from 10 to 50. The head is GRPO's by construction; what the merge adds is that the two models' lists complement each other below the head (hit@100 above both). k was not tuned on validation, so no single k is claimed. The cost is a second model online, to be measured with the serving benchmark.

### Training signal and calibration

From `analysis/analyze_training.py`:

- **Every update is clipped.** The gradient norm has a median of 2.3 to 2.7, against a limit of 0.3, in all 1,728 steps of both seeds. The step size is set by the clip, so a weaker or stronger penalty mostly changes the direction of an update, not its size. This may be one reason the half-penalty run changed so little.
- **The learning signal goes mostly to popular targets.** Groups with a hit are 77% of prompts whose target is popular, 27% for mid and 12% for rare. Popular targets are 23% of training prompts but 48% of the groups that produce a signal.
- **GRPO makes the model overconfident.** Mean top-1 probability rises from 0.16 to 0.38 while top-1 accuracy stays at about 0.14; expected calibration error rises from 0.03 to 0.24. For the most confident 10% of test sequences the model gives 0.99 and is right 60% of the time. Scores that feed a downstream ranker or a blend of retrieval channels would need recalibration.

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
- [x] **P0-03** Validate the evaluation pipeline on the official Office checkpoint (`scripts/s0_eval_official.sh`)
- [x] **P0-04** SFT smoke test: loss drops, checkpoint saves and reloads (`scripts/s1_sft_smoke.sh`)
- [x] **P0-05** GRPO smoke test: non-zero advantages, peak memory and seconds per step recorded (`scripts/s2_grpo_smoke.sh`)

**Exit:** all three scripts run end to end on the target GPU.

### P1: SFT baseline

- [x] **P1-01** Train SFT on the full Office training set
- [x] **P1-02** Evaluate on the full validation and test splits and freeze the protocol
- [x] **P1-03** Check that the 0.5B baseline is strong enough to start GRPO

**Exit:** hit@K is in the same range as published results.

### P2: Training dynamics

The core of the project: understand what GRPO changes during training, and use that to choose the methods in P3.

Run and curves:

- [x] **P2-01** Make SFT and GRPO resumable across GPU sessions
- [x] **P2-02** Train GRPO for one epoch and save a checkpoint every 10%
- [x] **P2-03** Track hit@10, hit@500, entropy and KL over training steps, and find which moves first
- [x] **P2-04** Compute equivalent candidates for each checkpoint

Who gains and who loses:

- [x] **P2-05** Split the changes by popularity of the target item, including rarely seen items
- [x] **P2-06** Measure exposure: share of popular items and catalogue coverage in the top K, SFT vs GRPO

Reward hacking checks:

- [x] **P2-07** Compare the training reward signal with held-out accuracy over time
- [x] **P2-08** Explain the gap found in P2-07: it comes from the auxiliary prompts

Mechanism:

- [x] **P2-09** Penalty audit: which items receive negative advantages, by popularity and SFT rank, and how often they are the right answer for other users
- [x] **P2-10** Locate the KL growth and where probability mass moves
- [ ] **P2-11** Control runs, one factor at a time: penalty on misses x0.5 (done, no large effect), KL coefficient, group size, rank-aware term of the reward
- [x] **P2-14** Second seed of standard GRPO: which findings hold across seeds
- [x] **P2-15** Locate the recall loss: the top 500 reorders mostly at the first SID level
- [x] **P2-13** Audit the reward labels: one target per history, and validation targets in the training reward; neither explains the recall loss
- [ ] **P2-12** (optional) Control run with Qwen2.5-Instruct generation defaults in the rollouts (temperature 0.7, repetition penalty 1.1)

**Exit:** an explanation of who gains and who loses that is supported by at least one control run.

### P3: Improvement methods

Target: keep the NDCG@10 gain of GRPO with hit@500 no lower than SFT. P2 decides the order.

Established practices, applied first:

- [ ] **P3-01** Guardrail checkpoint selection: best hit@10 subject to a limit on hit@500 loss (early checkpoints are unlikely to help: recall falls first and recovers later)
- [x] **P3-02** Candidate merging: GRPO for the first 10 to 50 slots, then SFT; keeps GRPO's NDCG@10 gain with SFT-level recall in both seeds
- [ ] **P3-03** Weight interpolation between the SFT and GRPO models
- [ ] **P3-04** Stronger KL regularization toward the SFT model
- [ ] **P3-05** Ground-truth injection into each rollout group
- [x] **P3-10** Popularity-debiased advantages (inverse propensity weighting, `POP=0.5`): loses the head gain without restoring mid-popularity recall
- [x] **P3-11** GRPO on the next-item task only, without the auxiliary title prompts: same head metrics, lower recall of rare items

Project-specific methods to explore:

- [ ] **P3-06** Reproduce out-of-rollout anchoring from Better Rankers as the reference method
- [ ] **P3-07** Lighter penalty on misses: a constant weight first, then weights from popularity or from what similar users buy next
- [ ] **P3-08** Ablate P3-07 against full penalty, no penalty, and random down-weighting at the same rate
- [ ] **P3-09** Compare all methods on a hit@10 vs hit@500 trade-off plot
- [ ] **P3-12** Correct reward labels: count any next item seen after the same history as a hit, and keep validation targets out of the reward

**Exit:** at least one method shows a measured improvement over GRPO. Methods are selected on validation data only, without the 473 sequences whose targets leak into the reward.

### P4: Training infrastructure

The GRPO trainer is MiniOneRec's subclass of the TRL `GRPOTrainer` on one GPU; rollouts are sampled constrained beam search with `transformers` `generate` inside the training process. DeepSpeed ZeRO or FSDP would not help: they shard a model across GPUs, and the 0.5B model already fits on one.

Verified speed-ups, each checked against the upstream computation:

- [x] **P4-01** Faster GRPO steps within TRL: score each group's shared prompt once with a block-diagonal 4D mask (log-probabilities equal to upstream within 5e-7), compute logits only where needed, re-enable flash and memory-efficient attention; 12.7 to 4.2 s per step on the same A5000 (-67%), with the update part from 9.5 to 1.3 s
- [x] **P4-02** Faster SFT: logits only at labeled positions (loss equal to upstream up to float error)
- [x] **P4-03** Exact evaluation in one forward pass: all SIDs scored through a prefix tree and a 4D mask (equal to scoring each SID separately within 2e-6), so every checkpoint is evaluated during training without beam search
- [x] **P4-04** Fault tolerance on preemptible GPU sessions: SFT and GRPO resume from the last persisted checkpoint; a resumed run is byte-identical to an uninterrupted one (P2-01)
- [x] **P4-05** Profile the step: rollout generation takes 69% to 72% of step time (median 2.7 s rollout vs 1.2 s update on the A5000)
  - Within the rollout, MiniOneRec's constrained logits processor takes only 7% (0.13 of 1.8 s for 32 prompts x 16 sampled beams on an RTX PRO 6000 MIG slice, `train/profile_rollout.py`), so optimizing it is ruled out. The rest is the model's own generation, likely dominated by each group's 16 separate copies of the prompt; sharing it is what an inference engine offers (P4-06)
- [ ] **P4-06** Rollouts on an inference engine (SGLang, colocated on the same GPU): sync weights after each update, match the current sampled constrained beam search, and check that training curves are unchanged; measure step time and peak memory

**Exit:** a faster step with the same training curves, or a measured reason why the engine does not pay off at this scale.

### P5: Serving cost and larger-scale validation

- [ ] **P5-01** Measure QPS under a p95 latency SLO at the beam width each model needs
- [ ] **P5-02** Extend to Qwen2.5-1.5B, the Industrial dataset and one dataset from another source
- [ ] **P5-03** Run three seeds with paired bootstrap confidence intervals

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

The venv, HF cache and official checkpoint live in `/tmp/rlgr` (set `RLGR_SCRATCH` to change it), so rerun `setup.sh` after a pod restart. The smoke tests pass when:

- **S0:** the last line of `calc.py` (invalid SID count) is 0, and exact hit@10 is close to beam hit@10.
- **S1:** loss drops and `valid_sid_mass` is clearly above 0. If out of memory, set `MICRO=8`.
- **S2:** `frac_groups_zero_variance` is not 1 at every step; if it is, rerun S1 with `SAMPLE=8000`. If out of memory, set `TB=32 ACC=16`, which keeps 32 prompts per step.

```
rlgr_paths.py   where everything is read and written
scripts/        entry points: setup, environment, S0 to S4
train/          SFT and GRPO wrappers, checkpoint tools, rollout benchmarks
eval/           exact evaluation and dumps (GPU)
analysis/       figures and tables from saved results (CPU)
serve/          SGLang serving and baselines, see serve/README.md
results/        runs/  eval/  dumps/  figures/  serve/  env/
```

| Path | Purpose |
|---|---|
| `train/run_sft.py` | SFT wrapper: resumable, computes logits only where there are labels |
| `train/run_grpo.py` | GRPO wrapper: resumable, shared prompts, per-step logging, evaluates every checkpoint |
| `train/ckpt_state.py` | Saves and restores training state outside pod-local disk |
| `train/shrink_ckpt.py` | Stores a checkpoint in bfloat16 |
| `train/interpolate.py` | Interpolates the weights of two checkpoints |
| `train/profile_rollout.py`, `train/bench_rollout.py` | Where rollout time goes; rollout cost on SGLang |
| `eval/eval_exact.py` | Exact hit@K, NDCG@10, entropy and valid SID mass |
| `eval/dump_logp.py`, `analysis/analyze_mass.py` | Full item distributions, and where probability mass moves |
| `eval/eval_tasks.py` | Hit rates per RL prompt type |
| `eval/dump_topk.py` | Saves the top-K recommended items of a checkpoint |
| `analysis/plot_curves.py` | Curves and paired comparisons from per-user ranks |
| `analysis/analyze_dynamics.py` | Gains and losses by item popularity; reward signal vs held-out accuracy |
| `analysis/analyze_exposure.py` | Exposure by popularity, and an audit of what the reward penalizes |
| `analysis/analyze_training.py` | Gradient clipping, who gets a learning signal, calibration |
| `analysis/analyze_tail.py` | Who fills the top 500, and which SID level reorders it |
| `analysis/summarize_grpo.py` | Log summary and full-epoch time estimate |
| `analysis/candidate_merge.py` | Merges GRPO and SFT candidate lists |
| `rlgr_paths.py` | All input and output locations; every script imports it |
| `scripts/` | Environment setup, smoke tests (`s0` to `s2`), full SFT (`s3`) and full GRPO (`s4`) |

## Current status and limitations

- P0-03 is a pipeline check on 50 test sequences, not a benchmark: official beam search and exact scoring both gave hit@10 = 0.16, with no invalid SIDs.
- Better Rankers uses Qwen2.5-1.5B-Instruct, so its numbers are a reference point, not a like-for-like comparison.
- GRPO hyperparameters follow the published configuration (one epoch, learning rate 1e-5, 32 prompts per step, 16 candidates, KL coefficient 1e-3, gradient clipping at 0.3) and were not tuned for the 0.5B model. Held-out metrics plateau by mid-training while KL keeps rising, so training length is not the limit. The clip is active at every step, so it, rather than the learning rate, sets the update size. Methods are compared with baselines under the same configuration.
- The end-of-training hit@500 change is within the interval, and is much smaller than the -5.14 points published for Qwen2.5-1.5B-Instruct. The cause is open: model size, base vs Instruct weights, and rollout sampling settings all differ or may differ. P2-12 would test the last one.
- 15 pairs of items share a SID in the released data. They are kept as is and counted as one SID.
- The evaluation prompt follows the official script, whose wording differs from the SFT training prompt.

## Acknowledgements

Built on [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) (Apache-2.0), which provides the data splits, SIDs, and SFT and GRPO training code. The upstream code is cloned at setup and not redistributed here.
