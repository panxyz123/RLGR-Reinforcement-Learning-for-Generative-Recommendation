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

Every section names the files its numbers come from. `scripts/run_analysis.sh` regenerates all of them on a CPU in about a minute.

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

*Source: `results/analysis/curves_grpo_base.txt`, `results/analysis/curves_grpo_base_seed1.txt`; seed difference: `results/analysis/compare_runs.txt`; step times: `results/analysis/analyze_run_logs.txt`; SFT entropy and SID mass: `results/eval/eval.jsonl`.*

### Where the change comes from

The small net change in hit@500 hides larger movements in opposite directions. Change at the end of training by popularity of the target item, on test (intervals clustered by user), for the two seeds. Validation is left out because part of it leaks into the RL reward (see [Reward labels](#reward-labels-in-the-upstream-rl-code)).

| Target item (training purchases) | Share of sequences | NDCG@10, seed 42 | NDCG@10, seed 1 | hit@500, seed 42 | hit@500, seed 1 |
|---|---|---|---|---|---|
| Popular (over 60) | 17% | +2.48 ±1.13 | +2.06 ±1.28 | +1.30 ±1.65 | -2.37 ±1.84 |
| Mid (6 to 60) | 56% | +0.06 ±0.42 | +0.68 ±0.48 | **-2.82 ±1.33** | **-5.92 ±1.58** |
| Rare (0 to 5) | 26% | +0.02 ±0.37 | +0.39 ±0.46 | **+1.94 ±1.57** | **+1.94 ±1.60** |

Consistent in both seeds: popular targets gain about 2 to 2.5 points of NDCG@10, mid-popularity targets lose recall (already by step 346: -3.5 and -3.7), and rare targets gain recall. The share of the NDCG@10 gain from popular targets varies between seeds (91% and 42%), as does their hit@500. The popularity groups were chosen after a first look at the data.

![Dynamics by popularity](results/figures/dynamics_grpo_base.png)

*Source: `results/analysis/compare_runs.txt`, `results/analysis/dynamics_grpo_base.txt`, `results/analysis/dynamics_grpo_base_seed1.txt`.*

### What the reward does to each popularity group at the start

The top 16 of the SFT model on 2,000 training sequences approximates a GRPO rollout at step 0. Only groups with a hit produce advantages:

| Candidate (training purchases) | Share of the catalogue | Hit rate per slot | Share of penalties | Net advantage |
|---|---|---|---|---|
| Popular (over 60) | 2% | 10.0% | 29% | +485 |
| Mid (6 to 60) | 53% | 4.8% | 62% | -377 |
| Rare (0 to 5) | 45% | 3.3% | 9% | -108 |

- **Exposure moves the same way.** On the test split, popular items go from 34% to 42% of the top 10, and mid-popularity items from 59% to 52%.
- **Some penalties hit plausible items.** Another user bought 16% of the penalized items right after the same last item, against 2.4% for items drawn by popularity.

A control run halves the penalty on misses (P2-11). At the end, mid-popularity hit@500 differs from standard GRPO by -0.11 ±1.09 points, and the overall metrics are unchanged within the intervals. With one seed per arm and seed-to-seed differences of about 2.4 points, this rules out a large effect only.

![Exposure and net advantage by popularity](results/figures/exposure_grpo_base.png)

*Source: `results/analysis/analyze_exposure.txt`; half-penalty run: `results/analysis/compare_runs.txt`.*

### Where probability mass goes

Full item distributions of 1,000 test sequences (`eval/dump_logp.py`, `analysis/analyze_mass.py`), renormalized over valid SIDs:

| Items (training purchases) | Share of the catalogue | SFT | GRPO, seed 42 | Change | Change, half penalty |
|---|---|---|---|---|---|
| Popular (over 60) | 2% | 19.7% | 36.4% | +16.7 ±1.2 | +15.6 |
| Mid (6 to 60) | 53% | 62.7% | 52.5% | -10.2 ±1.1 | -9.6 |
| Rare (0 to 5) | 45% | 17.5% | 11.0% | -6.5 ±0.4 | -6.0 |

- **73 popular items nearly double their share of probability**, whatever the user actually buys next, in both seeds (+16.7 ±1.2 and +20.2 ±1.4 points). The typical probability of mid targets falls 2.8 times (seed 42) and 7.1 times (seed 1), that of rare targets 3.4 and 9.8 times; that of popular targets is unchanged in seed 42 and falls 1.8 times in seed 1.
- **The shift is broad, not a few collapses.** In seed 42, about 1,200 items per sequence lose more than 10x probability and about 11 gain more than 10x; mass in the model's own top 10 rises from 0.31 to 0.59.
- **Halving the penalty changes the shift by less than changing the seed does** (+15.6 with half the penalty, against +16.7 and +20.2).

*Source: `results/analysis/analyze_mass.txt`.*

### Is it reward hacking?

On the next-item task, a training sample (2,000 sequences) and held-out data move alike: hit@16 +1.3 ±1.0 points on training data, +0.6 on test. So the model is not exploiting the training prompts. The larger rise in the training reward log (+6.2 points in groups with a hit) does not come from this task; it comes from the auxiliary prompts, which are about 30% of RL prompts and are not evaluated. Exact hit@16 on 500 training prompts per type (`eval/eval_tasks.py`, 278 and 222 for the two item-text templates):

| RL prompt type | Share of RL prompts | SFT | GRPO | Change |
|---|---|---|---|---|
| Next item, SID history (the evaluated task) | 70% | 32.4 | 32.2 | -0.2 |
| Item title to SID | 12% (with descriptions) | 62.6 | 86.0 | +23.4 |
| Item description to SID | | 6.8 | 44.1 | +37.4 |
| Next item, title history | 18% | 8.8 | 22.4 | +13.6 |

Weighted by their shares, these changes predict a rise of 5.7 points in groups with a hit, close to the 6.2 in the training log. **The training reward curve mostly tracks the auxiliary tasks**, so it says little about the task that is evaluated. This is not reward hacking: the auxiliary gains are real on those prompts. Whether they hold on held-out sequences is not measured.

*Source: `results/analysis/analyze_run_logs.txt`, `results/analysis/dynamics_grpo_base.txt`; hit rates by prompt type: `results/eval/tasks.jsonl`.*

### What the auxiliary prompts do: a control run

Same training with the next-item task only (P3-11, `MAIN_ONLY=1`), one pass over the same 38,924 next-item prompts (1,217 steps). Change vs standard GRPO at the end, on test, intervals clustered by user:

| Target item | NDCG@10 | hit@10 | hit@500 |
|---|---|---|---|
| All | +0.10 ±0.26 | +0.06 ±0.48 | **-0.84 ±0.81** |
| Rare (0 to 5) | -0.13 ±0.22 | -0.23 ±0.55 | **-2.49 ±1.40** |
| Mid (6 to 60) | +0.22 ±0.33 | +0.11 ±0.63 | +0.11 ±1.23 |
| Popular (over 60) | +0.08 ±0.99 | +0.36 ±1.63 | -1.42 ±1.22 |

- **The auxiliary prompts do not help the head, and may protect recall of rare items.** Without them, the rare-item hit@500 gain over SFT, present in both standard seeds, disappears; the difference (-2.49 ±1.40) is about the size of the seed-to-seed variation, so this needs a second seed.
- **They do not explain the mid-popularity loss**, which appears with or without them (-2.71 ±1.27 points vs SFT on test without them).
- **Without them the model drifts further, not less.** KL to SFT over the last 200 steps is 33.9, against 21.8 and 27.2 for the two standard seeds; valid SID mass ends at 0.39, against 0.62 and 0.45 (SFT 0.57).
- Steps take 2.1 s instead of 4.0 s, because the title prompts are long.

*Source: `results/analysis/compare_runs.txt`, `results/analysis/analyze_run_logs.txt`.*

### Reward labels in the upstream RL code

Two issues in how MiniOneRec `rl.py` maps a prompt to its target (code reading, sizes measured):

- **One target per history.** The reward looks up the target through a dict keyed by the purchase history, so rows with the same history keep only the last target written. 16.1% of training rows (6,265) are rewarded against another user's next item, and their own next item is penalized when sampled. Most of these histories are a single item bought by many users (up to 126), so this is normal data, not duplication.
- **Validation targets in the training reward.** The dict is also updated with the validation set, so 423 training histories take their target from validation (364 of them change). For 473 validation sequences the label used in training is their own target; they gain +3.19 ±1.39 and +2.74 ±1.52 points of NDCG@10 (seeds 42 and 1), against +0.60 ±0.38 and +1.16 ±0.43 for the rest of validation. Test targets are not used.

Neither explains the mid-popularity recall loss. The mislabeled targets have the same popularity mix as all training rows (rare/mid/popular 14/64/22 vs 15/63/22), and only 104 test sequences have a training history for which their own target was ever the label (hit@500 change 0.0 in seed 42; in seed 1, two of them drop out). On test sequences whose history never appears in training, mid-popularity targets still lose -2.4 ±1.4 and -5.8 ±1.7 points. Where the history does appear but with other next items, they lose -9.0 ±5.1 and -8.5 ±5.6 (188 sequences).

All runs so far share both issues, so comparisons between runs are fair. Results are reported on test.

*Source: `results/analysis/analyze_reward_labels.txt`.*

### Rebalancing the learning signal does not restore recall (P3-10)

Popular targets get 41% of the next-item groups that carry a learning signal. To test whether this allocation causes the recall loss, a run weights each next-item group by (c + 1)^-0.5 of its target popularity c after group normalization (`POP=0.5`), which brings the popular share down to 19%, close to their share of prompts. It was stopped at step 975 of 1,728, once the outcome was clear. Test, change vs SFT at step 865:

| Run | NDCG@10 | Mid-popularity hit@500 | Popular NDCG@10 | KL to SFT |
|---|---|---|---|---|
| Standard GRPO, seed 42 | +0.17 | -2.89 | +2.47 | 18.7 |
| Standard GRPO, seed 1 | +0.56 | -5.48 | +1.65 | 24.5 |
| Popularity-weighted, seed 42 | +0.01 | -5.08 | **-2.01** | 12.2 |

- **The cost is clear:** popular-target NDCG@10 is 4.5 ±1.5 and 3.7 ±1.4 points below standard seeds 42 and 1, and the overall NDCG gain is gone.
- **The benefit does not appear:** mid-popularity hit@500 is 2.2 ±1.4 points lower than in standard seed 42 and level with seed 1 (+0.4 ±1.5), although KL to SFT is lower than in both.

Lowering the weight of popular targets removes the head gain but does not bring mid-popularity recall back, so this allocation is not shown to be the cause. One seed, stopped early: this rules out a large benefit only.

*Source: `results/analysis/compare_runs.txt`, `results/analysis/analyze_run_logs.txt`.*

### What causes the recall loss: a planned experiment (P2-15, P2-16)

NDCG@10 depends on the first 10 ranks and hit@500 on who crosses rank 500, so one can rise while the other falls. **Why recall falls is not established here yet.** Better Rankers attributes it to the penalty: for each training prompt GRPO samples 16 items, and when the target is among them, the other 15 get a negative advantage.

The deciding experiment sets these penalties to 0 (`MISS=0`) and changes nothing else. The design and the rule below were fixed before any of the runs existed (`analysis/analyze_no_penalty.py`):

- **Runs:** without penalties, seeds 42 and 1, stopped at step 346 and compared with the standard runs at the same step.
- **Outcome D:** hit@500 without penalties minus standard, on all 4,866 test sequences, averaged over the two seeds. Standard GRPO loses 1.83 ±0.76 points at this step.
- **Check:** mean KL to SFT over the last 100 steps must be at least half that of the standard runs. A model that has not learned cannot lose recall.

| 95% interval of D | D | Reading |
|---|---|---|
| above 0 | at least 0.9 (half the loss) | Penalties are the main cause at this step |
| above 0 | below 0.9 | Penalties are part of the cause |
| reaches 0, upper end below 0.9 | | Penalties are not the main cause |
| reaches 0, upper end 0.9 or more | | Undecided; the runs are continued |

*Source of the reference loss: `results/analysis/compare_runs.txt`.*

### Keeping both: candidate merging (P3-02)

Without further training, the GRPO model can fill the first k slots and the SFT model the rest, as two retrieval channels are merged in production (`analysis/candidate_merge.py`, from the top-500 lists on test). Change vs SFT:

| Candidates | NDCG@10, seed 42 | hit@100, seed 42 | hit@500, seed 42 | NDCG@10, seed 1 | hit@100, seed 1 | hit@500, seed 1 |
|---|---|---|---|---|---|---|
| GRPO alone | +0.47 ±0.32 | -0.23 ±0.77 | -0.84 ±0.88 | +0.84 ±0.38 | -1.81 ±0.87 | -3.23 ±1.00 |
| GRPO first 20, then SFT | +0.47 ±0.32 | +0.35 ±0.18 | +0.06 ±0.07 | +0.84 ±0.38 | +0.51 ±0.23 | +0.02 ±0.04 |
| GRPO first 50, then SFT | +0.47 ±0.32 | +0.68 ±0.40 | +0.10 ±0.13 | +0.84 ±0.38 | +0.58 ±0.48 | +0.04 ±0.11 |

The merged list keeps all of GRPO's NDCG@10 gain and is at least as good as SFT on recall, in both seeds and for every k from 10 to 50. The head is GRPO's by construction; what the merge adds is that the two models' lists complement each other below the head (hit@100 above both). k was not tuned on validation, so no single k is claimed. The cost is a second model online, to be measured with the serving benchmark.

*Source: `results/analysis/candidate_merge.txt`.*

### One model instead of two: weight interpolation (P3-03, in progress)

Averaging the weights of the SFT and GRPO models keeps serving at the cost of one model (`train/interpolate.py`). First point, 25% GRPO, seed 42, on test:

| | NDCG@10 | hit@100 | hit@500 |
|---|---|---|---|
| vs SFT | +0.20 ±0.14 | +0.27 ±0.40 | +0.14 ±0.44 |
| vs GRPO | -0.27 ±0.28 | +0.49 ±0.66 | +0.99 ±0.82 |

It keeps part of the NDCG@10 gain at SFT-level recall. More ratios and the second seed are needed before a ratio can be chosen on validation.

*Source: `results/analysis/compare_runs.txt`.*

### Holding the tail during training: out-of-rollout anchor (P3-06, implemented)

The anchor of Better Rankers adds one loss term on items GRPO did not sample. For each prompt, 16 unsampled items are drawn at every step, and their scores are compared with the SFT model after a softmax over those 16 only:

```
loss = GRPO loss + 0.1 * KL( softmax(SFT scores) || softmax(policy scores) )
```

Adding a constant to all 16 scores costs nothing, so probability can still move to the head; the order and gaps among unsampled items are held. The existing KL term covers only sampled tokens. `train/anchor.py` is written from the paper, which released no code; anchors are scored in the same forward pass as the rollouts, with rollout log-probabilities unchanged within 5e-7.

The paper draws anchors that share the first SID code with a rollout candidate. `SCOPE=mixed` instead draws half of the anchors from the whole catalogue (P3-13, not run).

*Not trained yet. Code checks: `results/analysis/tests.txt`.*

### Training signal and calibration

From `analysis/analyze_training.py`:

- **Every update is clipped.** The gradient norm has a median of 2.3 to 2.7, against a limit of 0.3, in all 1,728 steps of both seeds. So the clip sets the size of the gradient, and a weaker or stronger penalty can only change its direction.
- **The learning signal goes mostly to popular targets.** Groups with a hit are 77% of prompts whose target is popular, 27% for mid and 12% for rare. Popular targets are 23% of training prompts but 48% of the groups that produce a signal.
- **GRPO makes the model overconfident.** Mean top-1 probability rises from 0.16 to 0.38 (seed 42) and 0.44 (seed 1) while top-1 accuracy stays at about 0.14; expected calibration error rises from 0.03 to 0.24 and 0.29. For the most confident 10% of test sequences the models give 0.99 or more and are right 60% and 57% of the time. Scores that feed a downstream ranker or a blend of retrieval channels would need recalibration.

*Source: `results/analysis/analyze_training_grpo_base.txt`, `results/analysis/analyze_training_grpo_base_seed1.txt`.*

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
- [x] **P2-11** Control run: penalty on misses x0.5, no large effect. The other factors are under "Not planned for now" in P3
- [x] **P2-14** Second seed of standard GRPO: which findings hold across seeds
- [ ] **P2-15** Establish the cause of the recall loss; decided by P2-16
- [ ] **P2-16** Experiment without penalties (`MISS=0`), two seeds, compared at step 346 under a rule fixed in advance
- [x] **P2-13** Audit the reward labels: one target per history, and validation targets in the training reward; neither explains the recall loss

**Exit:** an explanation of who gains and who loses that is supported by at least one control run.

### P3: Improvement methods

Target: keep the NDCG@10 gain of GRPO with hit@500 no lower than SFT.

Next, all on corrected reward labels (`FIX_LABELS=own`) and in this order:

- [ ] **P3-12** Corrected reward labels as the GRPO baseline: every training row is rewarded against its own target. Upstream rewards 8,127 of 55,290 prompts against another item. Seed 1 trained; seed 42 open
- [ ] **P3-15** Softmax DPO (`SDPO=1`) with 15 random negatives per target, as the reference without rollouts: is GRPO worth its cost when the reward is only hit or miss?
- [ ] **P3-21** S-DPO with the policy's own rollouts as negatives (`SDPO=1 NEG=beam`): only the source of the negatives changes against P3-15. Rule fixed on Dec 28, 2026 before the run, on hit@500 at step 1728 (seed 1, 95% intervals): below SFT means hard negatives cost recall even with the target always present; above SFT and not below random negatives means they are not the cause; anything else means they explain part of it
- [ ] **P3-22** GRPO without the rank penalty (`FIX_LABELS=own RANK=0`), as an ablation if P3-23 helps: is the gain from the judge, or only from lighter penalties on the most probable misses?
- [ ] **P3-23** GRPO with a judge (`FIX_LABELS=own JUDGE=0.3`, `train/judge.py`): misses that a frozen co-purchase table supports for this history earn up to 0.3 and no penalty. Goal: better NDCG@10 at SFT-level recall. Rules fixed on Dec 29, 2026 before the run, at step 1728 with 95% intervals, seed 1 first. Goal met: against SFT, NDCG@10 is higher and hit@500 is not lower, by at most 1 point and not significantly. The judge helps: against corrected-label GRPO, hit@500 is higher and NDCG@10 is not lower. It fails if hit@1 or hit@10 is lower than with corrected-label GRPO
- [ ] **P3-18** (`scripts/s6_fifth_channel.sh`) Generative model as a fifth retrieval channel next to the traditional four, 500 candidates after removing duplicates
- [ ] **P3-03** Weight interpolation between the SFT and GRPO models: 25% GRPO keeps SFT recall with part of the NDCG@10 gain (one seed, upstream labels). Needs evaluation only, no training
- [ ] **P3-09** Compare all methods on an NDCG@10 vs hit@500 trade-off plot, from saved results

Done, with the upstream labels:

- [x] **P3-02** Candidate merging: GRPO for the first 10 to 50 slots, then SFT; keeps GRPO's NDCG@10 gain with SFT-level recall in both seeds
- [x] **P3-06** Out-of-rollout anchor from Better Rankers, reimplemented (`ANCHOR=0.1`), full epoch, two seeds: SFT-level hit@500 with NDCG@10 above SFT, from one model. To be repeated on corrected labels
- [x] **P3-10** Popularity-debiased advantages (inverse propensity weighting, `POP=0.5`): loses the head gain without restoring mid-popularity recall
- [x] **P3-11** GRPO on the next-item task only, without the auxiliary title prompts: same head metrics, lower recall of rare items (one seed)
- [x] **P3-14** Two-stage traditional recommender on the same data (item CF, SASRec, text and popularity channels, LightGBM ranker), compared with SFT, GRPO and the anchor model (`scripts/s5_traditional.sh`)

Not planned for now:

| Method | Why not now |
|---|---|
| **P3-01** Checkpoint selection under a limit on hit@500 loss | No step works in both seeds: at step 692, seed 42 has NDCG@10 +0.48 with hit@500 -0.47, while seed 1 is at its lowest hit@500 (-4.8) |
| **P3-04** Stronger KL regularization toward SFT | The KL term covers sampled tokens only, while the recall loss is among items that are not sampled; the anchor constrains those directly |
| **P3-05** Ground-truth injection into each rollout group | Not a standard part of GRPO; P3-15 tests a method that always contains the target by design |
| **P3-07, P3-08** Lighter penalties on misses, and their ablations | Half the penalty changes nothing measurable, and no penalty removes the NDCG@10 gain together with the recall loss (full run on seed 1), so a weight in between is unlikely to give both |
| **P3-13** Anchors from the whole catalogue (`SCOPE=mixed`) | The published version already brings hit@500 back to SFT level, so there is little left for the variant to recover |
| **P3-16** The ranker of the traditional recommender as the reward model | Replaced by P3-23, which needs only a co-purchase table and keeps the exact hit as the largest reward. MiniOneRec reports worse results when SASRec scores are the reward and suspects reward hacking |
| **P3-17** Partial credit by shared SID prefix or text similarity | Text similarity ranks the target below the SFT order (`analysis/select_judge.py`), and high similarity is often only a shared brand |
| **P3-19** Every next item seen after the same history counts as a hit (`FIX_LABELS=all`) | Estimated to remove only 2.8% of the penalties, while halving all of them had no measurable effect |
| **P3-20** An LLM as judge of the candidates | About 885,000 candidates to score per epoch; similarity to the target is already available from the item text embeddings (P3-17) |
| Rest of **P2-11** (KL coefficient, group size, rank-aware term) and **P2-12** (Qwen2.5-Instruct generation defaults in the rollouts) | Tuning runs that do not address the missing signal: doubling the group raises the share of prompts with a hit from about 37% to 42% |

**Exit:** at least one method shows a measured improvement over GRPO. Methods are selected on validation data only, without the 473 sequences whose targets leak into the reward.

### P4: Training infrastructure

The GRPO trainer is MiniOneRec's subclass of the TRL `GRPOTrainer` on one GPU; rollouts are sampled constrained beam search with `transformers` `generate` inside the training process. DeepSpeed ZeRO or FSDP would not help: they shard a model across GPUs, and the 0.5B model already fits on one.

Verified speed-ups, each checked against the upstream computation (tests: `tests/`, output: `results/analysis/tests.txt`; times: `results/analysis/analyze_run_logs.txt`):

- [x] **P4-01** Faster GRPO steps within TRL: score each group's shared prompt once with a block-diagonal 4D mask (log-probabilities equal to upstream within 5e-7), compute logits only where needed, re-enable flash and memory-efficient attention; 12.7 to 4.2 s per step on the same A5000 (-67%), with the update part from 9.5 to 1.3 s
- [x] **P4-02** Faster SFT: logits only at labeled positions (loss equal to upstream up to float error)
- [x] **P4-03** Exact evaluation in one forward pass: all SIDs scored through a prefix tree and a 4D mask (equal to scoring each SID separately within 2e-6), so every checkpoint is evaluated during training without beam search
- [x] **P4-04** Fault tolerance on preemptible GPU sessions: SFT and GRPO resume from the last persisted checkpoint; a resumed run is byte-identical to an uninterrupted one (P2-01)
- [x] **P4-05** Profile the step: rollout generation takes 69% to 72% of step time (median 2.7 s rollout vs 1.2 s update on the A5000)
  - Open: save a breakdown of the rollout itself (`train/profile_rollout.py`: constrained logits processor vs model), which decides whether an inference engine is worth it (P4-06)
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
baselines/      two-stage traditional recommender
analysis/       figures and tables from saved results (CPU)
tests/          CPU tests on tiny random models
serve/          SGLang serving and baselines, see serve/README.md
results/        runs/  eval/  dumps/  figures/  serve/  env/  analysis/  traditional/
```

| Path | Purpose |
|---|---|
| `train/run_sft.py` | SFT wrapper: resumable, computes logits only where there are labels |
| `train/run_grpo.py` | GRPO wrapper: resumable, shared prompts, per-step logging, evaluates every checkpoint |
| `train/anchor.py` | Out-of-rollout anchor: which items are drawn, and the loss |
| `train/labels.py` | Corrected reward labels (`FIX_LABELS=own` or `all`) |
| `baselines/run_traditional.py`, `analysis/compare_traditional.py` | Traditional two-stage recommender, and its comparison with the generative models |
| `train/sdpo.py` | Softmax DPO: random negatives and the loss (`SDPO=1`) |
| `baselines/fifth_channel.py` | Four traditional channels against the same plus a generative one |
| `train/ckpt_state.py` | Saves and restores training state outside pod-local disk |
| `train/shrink_ckpt.py` | Stores a checkpoint in bfloat16 |
| `train/interpolate.py` | Interpolates the weights of two checkpoints |
| `train/profile_rollout.py`, `train/bench_rollout.py` | Where rollout time goes; rollout cost on SGLang |
| `eval/eval_exact.py` | Exact hit@K, NDCG@10, entropy and valid SID mass |
| `eval/dump_logp.py`, `analysis/analyze_mass.py` | Full item distributions, and where probability mass moves |
| `eval/eval_tasks.py` | Hit rates per RL prompt type |
| `eval/dump_topk.py` | Saves the top-K recommended items of a checkpoint |
| `analysis/compare_runs.py` | Paired difference between any two checkpoints, overall and by popularity |
| `analysis/analyze_run_logs.py` | Drift, step times and reward signal from the training logs |
| `analysis/analyze_reward_labels.py` | Size and effect of the reward label issues |
| `analysis/plot_curves.py` | Curves and paired comparisons from per-user ranks |
| `analysis/analyze_dynamics.py` | Gains and losses by item popularity; reward signal vs held-out accuracy |
| `analysis/analyze_exposure.py` | Exposure by popularity, and an audit of what the reward penalizes |
| `analysis/analyze_training.py` | Gradient clipping, who gets a learning signal, calibration |
| `analysis/analyze_no_penalty.py` | Decision rule and results of the experiment without penalties (P2-16) |
| `analysis/summarize_grpo.py` | Log summary and full-epoch time estimate |
| `analysis/candidate_merge.py` | Merges GRPO and SFT candidate lists |
| `rlgr_paths.py` | All input and output locations; every script imports it |
| `tests/` | Scoring, anchor and resume, each against a reference (`python -m pytest tests`, about 5 minutes) |
| `scripts/` | Environment setup, smoke tests (`s0` to `s2`), full SFT (`s3`), full GRPO (`s4`), traditional baseline (`s5`), fifth channel (`s6`), all CPU analyses (`run_analysis.sh`) |

## Current status and limitations

- P0-03 is a pipeline check on 50 test sequences, not a benchmark: official beam search and exact scoring both gave hit@10 = 0.16, with no invalid SIDs.
- Better Rankers uses Qwen2.5-1.5B-Instruct, so its numbers are a reference point, not a like-for-like comparison.
- GRPO hyperparameters follow the published configuration (one epoch, learning rate 1e-5, 32 prompts per step, 16 candidates, KL coefficient 1e-3, gradient clipping at 0.3) and were not tuned for the 0.5B model. Held-out metrics plateau by mid-training while KL keeps rising, so training length is not the limit. The clip is active at every step, so it, rather than the learning rate, sets the update size. Methods are compared with baselines under the same configuration.
- The end-of-training hit@500 change is -0.84 ±0.88 (seed 42) and -3.23 ±1.00 (seed 1), smaller than the loss of about 5.1 points published for Qwen2.5-1.5B-Instruct. The reason for the difference is open: model size, base vs Instruct weights, and rollout sampling settings all differ or may differ. The last one was not tested.
- 15 pairs of items share a SID in the released data. They are kept as is and counted as one SID.
- The evaluation prompt follows the official script, whose wording differs from the SFT training prompt.

## Acknowledgements

Built on [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) (Apache-2.0), which provides the data splits, SIDs, and SFT and GRPO training code. The upstream code is cloned at setup and not redistributed here.
