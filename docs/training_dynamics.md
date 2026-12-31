# Training dynamics of standard GRPO

Detailed analyses behind the README: what one epoch of standard GRPO changes, for whom, and why it is not reward hacking. All runs on this page use the upstream reward labels. Every section names the files its numbers come from; `scripts/run_analysis.sh` regenerates them on a CPU.

## Over training

One epoch of GRPO from this baseline, change in percentage points on the test split (95% paired interval). Two seeds, otherwise identical:

| | NDCG@10 | hit@10 | hit@100 | hit@500 | Candidates to match SFT hit@500 |
|---|---|---|---|---|---|
| GRPO seed 42, step 346 | -0.29 ±0.30 | -0.82 ±0.53 | -1.87 ±0.71 | -1.73 ±0.85 | 543 |
| GRPO seed 42, end | +0.47 ±0.32 | +0.43 ±0.54 | -0.23 ±0.77 | -0.84 ±0.88 | 521 |
| GRPO seed 1, end | +0.84 ±0.38 | +0.72 ±0.62 | -1.81 ±0.87 | -3.23 ±1.00 | 595 |

- **NDCG@10 improves by 4% to 7% over SFT**, while 4% to 19% more candidates are needed to match SFT recall at 500.
- **Recall falls early in both seeds.** Seed 42 then recovers most of it; seed 1 does not (hit@500 -4.8 points at its lowest). The two seeds differ by 2.4 ±1.0 points in final hit@500, so a single run cannot resolve smaller effects.
- **GRPO steps take 67% less time** than with the upstream code on the same RTX A5000 (12.7 s to 4.2 s per step in short benchmarks).

![GRPO vs SFT over training](../results/figures/curves_grpo_base.png)

*Source: `results/analysis/curves_grpo_base.txt`, `results/analysis/curves_grpo_base_seed1.txt`; seed difference: `results/analysis/compare_runs.txt`; step times: `results/analysis/analyze_run_logs.txt`; SFT entropy and SID mass: `results/eval/eval.jsonl`.*

### Where the change comes from

The small net change in hit@500 hides larger movements in opposite directions. Change at the end of training by popularity of the target item, on test (intervals clustered by user), for the two seeds. Validation is left out because part of it leaks into the RL reward (see [Reward labels](#reward-labels-in-the-upstream-rl-code)).

| Target item (training purchases) | Share of sequences | NDCG@10, seed 42 | NDCG@10, seed 1 | hit@500, seed 42 | hit@500, seed 1 |
|---|---|---|---|---|---|
| Popular (over 60) | 17% | +2.48 ±1.13 | +2.06 ±1.28 | +1.30 ±1.65 | -2.37 ±1.84 |
| Mid (6 to 60) | 56% | +0.06 ±0.42 | +0.68 ±0.48 | **-2.82 ±1.33** | **-5.92 ±1.58** |
| Rare (0 to 5) | 26% | +0.02 ±0.37 | +0.39 ±0.46 | **+1.94 ±1.57** | **+1.94 ±1.60** |

Consistent in both seeds: popular targets gain about 2 to 2.5 points of NDCG@10, mid-popularity targets lose recall (already by step 346: -3.5 and -3.7), and rare targets gain recall. The share of the NDCG@10 gain from popular targets varies between seeds (91% and 42%), as does their hit@500. The popularity groups were chosen after a first look at the data.

![Dynamics by popularity](../results/figures/dynamics_grpo_base.png)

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

![Exposure and net advantage by popularity](../results/figures/exposure_grpo_base.png)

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

This audit covers next-item prompts; a third issue, found later, is that 934 title prompts are rewarded against the next item of a one-item title history. In total 8,127 of 55,290 prompts are rewarded against another item than their own target (`train/labels.py`).

Two issues in how MiniOneRec `rl.py` maps a prompt to its target (code reading, sizes measured):

- **One target per history.** The reward looks up the target through a dict keyed by the purchase history, so rows with the same history keep only the last target written. 16.1% of training rows (6,265) are rewarded against another user's next item, and their own next item is penalized when sampled. Most of these histories are a single item bought by many users (up to 126), so this is normal data, not duplication.
- **Validation targets in the training reward.** The dict is also updated with the validation set, so 423 training histories take their target from validation (364 of them change). For 473 validation sequences the label used in training is their own target; they gain +3.19 ±1.39 and +2.74 ±1.52 points of NDCG@10 (seeds 42 and 1), against +0.60 ±0.38 and +1.16 ±0.43 for the rest of validation. Test targets are not used.

Neither explains the mid-popularity recall loss. The mislabeled targets have the same popularity mix as all training rows (rare/mid/popular 14/64/22 vs 15/63/22), and only 104 test sequences have a training history for which their own target was ever the label (hit@500 change 0.0 in seed 42; in seed 1, two of them drop out). On test sequences whose history never appears in training, mid-popularity targets still lose -2.4 ±1.4 and -5.8 ±1.7 points. Where the history does appear but with other next items, they lose -9.0 ±5.1 and -8.5 ±5.6 (188 sequences).

The runs on this page share both issues, so comparisons between them are fair. A run on corrected labels behaves the same way (README, main table). Results are reported on test.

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

### Keeping both: candidate merging (P3-02)

Without further training, the GRPO model can fill the first k slots and the SFT model the rest, as two retrieval channels are merged in production (`analysis/candidate_merge.py`, from the top-500 lists on test). Change vs SFT:

| Candidates | NDCG@10, seed 42 | hit@100, seed 42 | hit@500, seed 42 | NDCG@10, seed 1 | hit@100, seed 1 | hit@500, seed 1 |
|---|---|---|---|---|---|---|
| GRPO alone | +0.47 ±0.32 | -0.23 ±0.77 | -0.84 ±0.88 | +0.84 ±0.38 | -1.81 ±0.87 | -3.23 ±1.00 |
| GRPO first 20, then SFT | +0.47 ±0.32 | +0.35 ±0.18 | +0.06 ±0.07 | +0.84 ±0.38 | +0.51 ±0.23 | +0.02 ±0.04 |
| GRPO first 50, then SFT | +0.47 ±0.32 | +0.68 ±0.40 | +0.10 ±0.13 | +0.84 ±0.38 | +0.58 ±0.48 | +0.04 ±0.11 |

The merged list keeps all of GRPO's NDCG@10 gain and is at least as good as SFT on recall, in both seeds and for every k from 10 to 50. The head is GRPO's by construction; what the merge adds is that the two models' lists complement each other below the head (hit@100 above both). k was not tuned on validation, so no single k is claimed. The cost is a second model online, to be measured with the serving benchmark.

*Source: `results/analysis/candidate_merge.txt`.*

### One model instead of two: weight interpolation (P3-03)

Averaging the weights of the SFT and GRPO models keeps serving at the cost of one model (`train/interpolate.py`). First point, 25% GRPO, seed 42, on test:

| | NDCG@10 | hit@100 | hit@500 |
|---|---|---|---|
| vs SFT | +0.20 ±0.14 | +0.27 ±0.40 | +0.14 ±0.44 |
| vs GRPO | -0.27 ±0.28 | +0.49 ±0.66 | +0.99 ±0.82 |

It keeps part of the NDCG@10 gain at SFT-level recall. Not continued: see the roadmap.

*Source: `results/analysis/compare_runs.txt`.*

### Training signal and calibration

From `analysis/analyze_training.py`:

- **Every update is clipped.** The gradient norm has a median of 2.3 to 2.7, against a limit of 0.3, in all 1,728 steps of both seeds. So the clip sets the size of the gradient, and a weaker or stronger penalty can only change its direction.
- **The learning signal goes mostly to popular targets.** Groups with a hit are 77% of prompts whose target is popular, 27% for mid and 12% for rare. Popular targets are 23% of training prompts but 48% of the groups that produce a signal.
- **GRPO makes the model overconfident.** Mean top-1 probability rises from 0.16 to 0.38 (seed 42) and 0.44 (seed 1) while top-1 accuracy stays at about 0.14; expected calibration error rises from 0.03 to 0.24 and 0.29. For the most confident 10% of test sequences the models give 0.99 or more and are right 60% and 57% of the time. Scores that feed a downstream ranker or a blend of retrieval channels would need recalibration.

*Source: `results/analysis/analyze_training_grpo_base.txt`, `results/analysis/analyze_training_grpo_base_seed1.txt`.*
