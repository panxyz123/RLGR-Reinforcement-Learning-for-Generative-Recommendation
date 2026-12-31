# RLGR: Reinforcement Learning for Generative Recommendation

What RL post-training does to the outputs it never samples, and why. A generative recommender is used as the testbed, because its output space can be enumerated and every side effect measured exactly.

## Why this matters

RL post-training sees only the outputs it samples. What it does to all the others is hard to measure in open-ended text, where the possible answers cannot be listed. A generative recommender removes that obstacle: it writes the next item as three Semantic ID (SID) tokens out of a catalogue of 3,444, so the probability and rank of every possible output can be computed before and after training, for every test prompt.

[Better Rankers, Worse Retrievers](https://arxiv.org/pdf/2611.22838) reports that GRPO improves the top of the list (NDCG@10) while the correct item drops out of the top 500 more often (hit@500). This project reproduces the effect on one GPU, follows it through training, finds its cause with controlled experiments, and derives what to check before and during an RL run.

## Highlights

- **The source of the negatives decides what post-training learns.** The same softmax DPO moves hit@500 by +3.5 points with random negatives and by -3.3 with the model's own rollouts. Comparisons with the model's own outputs favor the head; broad ones protect coverage.
- **In GRPO a reward of 0 is not neutral.** Rewards are compared with the group mean, so partial credit for one sample is a penalty for the rest. A denser reward doubled the number of outputs pushed down and made both metrics worse than standard GRPO.
- **Pressure spreads between prompts.** Items penalized often under some prompts lose rank where they are the correct answer.
- **GRPO raises NDCG@10 by 6%; softmax DPO with random negatives raises hit@500 by 6%** with 3x faster steps (two seeds each). An out-of-rollout anchor keeps about 60% of GRPO's gain without the recall loss.
- **14.7% of the RL prompts in the upstream code are rewarded against the wrong item**, found by audit and corrected here.
- **67% faster GRPO steps** on the same GPU, with log-probabilities equal to upstream within 5e-7.

## Results

Test split, 4,866 sequences from 2,024 users, scored over the full catalogue at the end of training. SFT reaches NDCG@10 11.43, hit@10 15.84, hit@100 30.66 and hit@500 51.25. Changes against SFT in percentage points, 95% intervals clustered by user, * = interval excludes 0:

| Method | Reward labels | Seeds | NDCG@10 | hit@10 | hit@100 | hit@500 |
|---|---|---|---|---|---|---|
| GRPO | upstream | 2 | **+0.66 ±0.32*** | +0.58 ±0.53* | -1.02 ±0.73* | **-2.03 ±0.83*** |
| GRPO | corrected | 1 | +0.64 ±0.33* | +0.37 ±0.54 | -0.58 ±0.79 | -2.10 ±0.95* |
| GRPO without penalties | upstream | 1 | -0.14 ±0.37 | -0.18 ±0.63 | +0.43 ±0.86 | +0.70 ±1.03 |
| GRPO + anchor | upstream | 2 | **+0.38 ±0.26*** | +0.06 ±0.39 | +0.39 ±0.54 | **-0.18 ±0.59** |
| GRPO + co-purchase judge | corrected | 1 | +0.04 ±0.37 | +0.39 ±0.62 | -3.00 ±0.90* | -4.23 ±1.09* |
| S-DPO, own rollouts as negatives | corrected | 1 | +0.28 ±0.33 | -0.49 ±0.58 | -1.77 ±0.86* | -3.33 ±1.05* |
| S-DPO, random negatives | corrected | 2 | -0.46 ±0.27* | -0.01 ±0.49 | **+1.87 ±0.63*** | **+3.12 ±0.72*** |

![Head and recall of every method against SFT](results/figures/tradeoff.png)

The intervals cover test sequences, not training seeds. Two seeds of the same method differ by 2.4 points of hit@500 for GRPO and 0.8 for S-DPO, so results from one seed are read with that in mind.

*Source: `results/analysis/tradeoff.txt`; seed differences: `results/analysis/compare_runs.txt`, `results/analysis/compare_sdpo.txt`; SFT: `results/eval/eval.jsonl`.*

## What changes during training

One epoch of standard GRPO, two seeds, a checkpoint every 10%:

- **Recall falls first.** After 20% of training hit@500 is down by 1.8 ±0.8 points while NDCG@10 has not moved (0.0 ±0.3). The head improves later.
- **Probability moves to a few outputs, whatever the prompt.** The 73 most popular items go from 19.7% to 36.4% of the probability mass (seed 42; +20.2 points in seed 1).
- **The model becomes overconfident.** Mean top-1 probability rises from 0.16 to 0.38 and 0.44, while top-1 accuracy stays at about 0.14.
- **The training reward says little about the target task.** Its rise comes mostly from the auxiliary prompts, 30% of the data. On the evaluated task, training and held-out data move alike, so this is not reward hacking.
- **Entropy does not track the damage.** It falls from 6.0 to between 3.6 and 4.2 nats with GRPO, but also to 3.8 and 3.9 with random-negative S-DPO, whose recall rises, and it goes up to 6.6 with rollout negatives, whose recall falls. Coverage has to be measured directly.

![GRPO against SFT over training](results/figures/curves_grpo_base.png)

*Details and sources: [docs/training_dynamics.md](docs/training_dynamics.md); step 346 of both seeds: `results/analysis/compare_runs.txt`; entropy: `results/eval/eval.jsonl`.*

## Why GRPO loses recall

For each prompt GRPO samples 16 candidates by constrained beam search, all near the top of the model's list. If the target is among them it is pushed up and the other 15 are pushed down; if not, all rewards are 0 and the group teaches nothing. Each step below changes one thing:

| Question | Experiment | Result |
|---|---|---|
| Is it the penalties? | GRPO with penalties on misses set to 0, seed 1 | hit@500 +3.9 ±1.1 points against standard GRPO, back at SFT level; the NDCG@10 gain is gone too |
| Is it the wrong reward labels? | GRPO on corrected labels | hit@500 still falls, -2.1 ±1.0 |
| Is it the sparse signal? About 65% of groups contain no target | S-DPO, where every group contains the target, with GRPO's own rollouts as negatives | No: hit@500 falls by 3.3 ±1.1 |
| Is it the source of the negatives? | The same S-DPO with 15 random items instead | Yes: hit@500 rises by 3.5 ±0.8, a difference of 6.9 ±1.1 (seed 1) |

**How the damage spreads.** A candidate that is wrong for one user is often right for another: 14.3% of rollout negatives were bought after the same last item in another training row, against 0.75% of random items. The pressure is also concentrated: 10% of the items take 74% of the rollout negatives. Items under more pressure in training then drop further as test targets, compared within the same popularity group. Their rank grows by an extra factor of about 1.5 with rollout negatives (effect +0.55 [+0.41, +0.70] in log2 of the rank), against +0.15 with random negatives. Holding the order of similar items that were not sampled, as the anchor does, brings recall back, which fits the same picture.

**Why random negatives help recall.** They come from the whole catalogue, so training teaches the target to beat typical items, which is what hit@500 measures, and no group of items is pushed down repeatedly. They rarely include the items just above the target, so they do little for the order of the top 10. Rare targets do not benefit: their hit@10 falls by 0.8 ±0.5 points.

The rules for the penalty and negative-source experiments were written down before the runs.

*Source: `results/analysis/compare_no_penalty_seed1.txt`, `compare_own_seed1.txt`, `compare_sdpo_beam_seed1.txt`, `analyze_negatives.txt`, `compare_sdpo.txt`; more detail on standard GRPO, including the check for reward hacking: [docs/training_dynamics.md](docs/training_dynamics.md).*

## Can a better reward improve both?

**A denser reward made it worse.** To fix the sparse signal and spare plausible misses, a judge gave up to 0.3 of the hit reward to candidates that a co-purchase table supports. It was chosen on validation, where it ranks the target above 88.3% of the other candidates, against 84.0% for the SFT order. After training, both NDCG@10 (-0.60 ±0.33) and hit@500 (-2.14 ±0.98) were below standard GRPO on corrected labels.

The reason is that GRPO subtracts the group mean, so credit for one candidate is a penalty for the rest. Groups without the target used to change nothing; now they pushed about 11 similar items down each. Candidates pushed down per prompt went from 5.5 to 11.7, and KL to SFT rose 2.7 times. **In GRPO a denser signal is not automatically a better one.** This explanation was worked out after the result.

**What a reward could give at most.** Reordering SFT's 16 candidates directly with a reward model, without training, gives a rough ceiling for the head. On validation:

| Order of the 16 candidates | NDCG@10 | hit@1 |
|---|---|---|
| SFT | 15.92 | 12.32 |
| Co-purchase judge | 16.24 | 11.13 |
| GRPO model, corrected labels | 16.53 | 12.53 |
| LightGBM ranker | **17.54** | **13.98** |

The judge had no room to beat GRPO, which this check would have shown before training. A LightGBM ranker that combines co-purchase, sequence, text and popularity signals does (+1.01 ±0.43 over GRPO): the head is limited by what the model and its reward know, and a stronger reward model would have to bring that in.

*Source: `results/analysis/select_judge.txt`, `compare_judge_seed1.txt`, `diagnose_judge.txt`, `reward_ceiling.txt`.*

## What carries over to other post-training work

| Lesson | Evidence here | How far it reaches |
|---|---|---|
| With group-normalized rewards, credit for one sample is a penalty for the others, and the size of the reward is lost | The judge: outputs pushed down per prompt from 5.5 to 11.7 | Follows from the formula, so any GRPO that subtracts the group mean and divides by the standard deviation |
| What an output is compared with decides what is learned | Random against rollout negatives, 6.9 points of hit@500 | Measured here only |
| Measure what was not sampled; training reward and entropy do not show it | Entropy falls in runs with rising and with falling recall | Measured here only |
| Estimate the ceiling first: reorder samples by the reward, without training | The judge's ceiling was not above GRPO, and training with it failed | Any task where samples can be scored |
| With a known correct answer, try DPO before RL | S-DPO uses the same labels as GRPO, needs no rollouts, and its steps are 3x faster | A rule of thumb; RL is needed when an output can be scored but no correct answer exists |
| Audit the reward before explaining the behavior | 14.7% wrong labels; correcting them did not remove the effect | General practice |

One 0.5B model and one dataset stand behind the measured rows; they are hypotheses for other settings, not general laws.

## Check against a full recommender

**On this dataset the traditional system is better, and that is expected.** A two-stage recommender on the same data (item co-purchase, SASRec, text similarity and popularity channels, then a LightGBM ranker) reaches NDCG@10 13.94 and hit@500 58.52.

| Test | Result |
|---|---|
| One generative model against one SASRec tuned for hit@500 | GRPO -3.7 ±1.3; **S-DPO +1.5 ±1.2** (two seeds each) |
| S-DPO as a fifth retrieval channel, same total of 500, hit@500 | +0.55 ±0.68, no better than adding a second SASRec (+0.69 ±0.50) |
| The same without the text channel | S-DPO +1.82 ±0.74, second SASRec +0.89 ±0.52, difference +0.92 ±0.79 |
| The same LightGBM ranker on 500 candidates of each model, NDCG@10 | SFT 13.93, GRPO 13.86, S-DPO 13.94: no measurable difference |
| A ranker that also sees the model's rank of each item, NDCG@10 against the ranker without it | SFT +0.16 ±0.25, GRPO +0.02 ±0.25, S-DPO +0.05 ±0.24, second SASRec -0.11 ±0.21 |

- **What S-DPO adds overlaps with a text channel.** It contributes more than a second SASRec only where the system has no text channel.
- **In front of a strong ranker, the choice of post-training makes no measurable difference here.** The ranker raises NDCG@10 by 1.8 to 3.1 points whatever the candidates, and neither GRPO's better head nor S-DPO's extra recall reaches the final top 10. Giving the ranker the generative model's own ranking as a feature does not change this: under the rule fixed before the run, the traditional features already cover it. Only the rank was tested, not scores or hidden states, and the rankers in that test were trained on 3,192 validation rows.
- **Why this data favors simple methods:** 500 candidates are 14.5% of a catalogue of 3,444 SIDs, so popularity alone reaches hit@500 43.96, and 38,924 training sequences are few for a 0.5B model. That these are the main reasons is our reading, not a tested claim.

Which stage calls for which objective, and how published systems decide: [docs/system_fit.md](docs/system_fit.md).

*Source: `results/analysis/compare_traditional.txt`, `compare_sdpo.txt`, `fifth_channel.txt`, `fifth_channel_without_text.txt`, `rerank_generative.txt`, `ranker_features.txt`.*

## Engineering

- **Exact full-catalogue evaluation.** `eval/eval_exact.py` scores every valid SID in one forward pass per batch, using a prefix tree and a 4D attention mask. hit@K is free of beam-pruning effects, so K = 500 can be compared across checkpoints.
- **Shared-prompt GRPO.** All 16 candidates of a user share one prompt. The wrapper processes it once per group instead of 16 times, with the same loss and gradients as upstream: 12.7 s to 4.2 s per step on the same RTX A5000.
- **Corrected reward labels.** Upstream finds the target of a prompt through a dict keyed by the history, so the last row written wins, validation targets enter the training reward, and some title prompts get another task's target. `train/labels.py` rewards every row against its own target.
- **Reproducible training on preemptible GPUs.** Runs resume from the last checkpoint and give the same result as an uninterrupted run (`tests/test_resume.py`).
- **Pinned rollout sampling.** Recent `transformers` versions can silently replace rollout temperature and repetition penalty with the model's own defaults. The wrapper resets them.

## Task

Given a user's purchase history, predict the next item.

| Component | Choice |
|---|---|
| Data | Amazon Reviews 2018, Office Products: 3,459 items, 38,924 training and 4,866 test sequences |
| Item IDs | MiniOneRec SIDs, 3 tokens per item, 3,444 unique |
| Model | Qwen2.5-0.5B (base) |
| Training | SFT, then GRPO with 16 constrained-beam candidates per prompt, or S-DPO with 15 negatives per target |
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

Understand what GRPO changes during training. Details: [docs/training_dynamics.md](docs/training_dynamics.md).

- [x] **P2-01 to P2-04** Resumable training, a checkpoint every 10%, metrics over training steps, equivalent candidates per checkpoint
- [x] **P2-05, P2-06** Who gains and who loses, by popularity of the target; exposure of popular items
- [x] **P2-07, P2-08** Reward signal against held-out accuracy: no reward hacking, the gap comes from the auxiliary prompts
- [x] **P2-09, P2-10** Penalty audit; where probability mass moves
- [x] **P2-11** Half the penalty on misses: no large effect
- [x] **P2-13** Audit of the reward labels
- [x] **P2-14** Second seed of standard GRPO
- [x] **P2-15, P2-16** Cause of the recall loss: penalties on misses (`MISS=0`; two seeds at step 346: hit@500 +2.1 ±0.8 against standard GRPO; full run on seed 1), then narrowed down to the source of the negatives in P3-21

**Exit met:** the recall loss is explained by controlled experiments.

### P3: Improvement methods

Goal: NDCG@10 above SFT with hit@500 no lower than SFT, by at most 1 point and not significantly.

Done:

- [x] **P3-02** Candidate merging, GRPO first and SFT below: keeps the head gain at SFT recall, at the cost of two models
- [x] **P3-06** Out-of-rollout anchor (`ANCHOR=0.1`), two seeds, upstream labels: meets the goal
- [x] **P3-09** All methods on one trade-off plot (`analysis/plot_tradeoff.py`)
- [x] **P3-10** Popularity-weighted advantages (`POP=0.5`): loses the head gain without restoring recall
- [x] **P3-11** GRPO without the auxiliary title prompts: same head, lower recall of rare items (one seed)
- [x] **P3-14** Two-stage traditional recommender on the same data (`scripts/s5_traditional.sh`)
- [x] **P3-15** Softmax DPO with random negatives (`SDPO=1`), two seeds: higher recall, slightly lower NDCG@10
- [x] **P3-18** Generative model as a fifth retrieval channel (`scripts/s6_fifth_channel.sh`): not shown to add more than a second SASRec, unless the text channel is missing
- [x] **P3-21** S-DPO with the policy's own rollouts as negatives (`NEG=beam`): recall falls below SFT, so the source of the negatives is the main cause under the rule fixed before the run
- [x] **P3-23** GRPO with a co-purchase judge (`JUDGE=0.3`): fails both criteria fixed before the run
- [x] **P3-25** The same ranker on the candidates of each model (`baselines/rerank_generative.py`): no clear difference in the final NDCG@10
- [x] **P3-27** Rankers with and without the generative model's rank as a feature (`baselines/ranker_features.py`): covered by the traditional features

Open:

- [ ] **P3-24** Anchor on corrected labels (`FIX_LABELS=own ANCHOR=0.1`), seed 1, then seed 42 if the goal is met
- [ ] **P3-12** Second seed of GRPO on corrected labels, so that the main table has two seeds for both methods

Not planned for now:

| Method | Why not now |
|---|---|
| **P3-01** Checkpoint selection under a limit on hit@500 loss | No step works in both seeds: at step 692, seed 42 has NDCG@10 +0.48 with hit@500 -0.47, while seed 1 is at its lowest hit@500 (-4.8) |
| **P3-03** Averaging the weights of two models | On a straight line between GRPO and S-DPO, SFT-level recall would leave about +0.2 of NDCG@10, less than the anchor gives. 25% GRPO with 75% SFT was measured at +0.20 ±0.14 |
| **P3-04** Stronger KL regularization toward SFT | The KL term covers sampled tokens only, while the anchor constrains the items that are not sampled |
| **P3-05** Ground-truth injection into each rollout group | Not a standard part of GRPO; P3-15 and P3-21 test groups that always contain the target |
| **P3-07, P3-08** Lighter penalties on misses | Half the penalty changes nothing measurable, and no penalty removes the NDCG@10 gain together with the recall loss |
| **P3-13** Anchors from the whole catalogue (`SCOPE=mixed`) | The published version already brings hit@500 back to SFT level |
| **P3-17** Partial credit by shared SID prefix or text similarity | Text similarity ranks the target worse than the SFT order does, and high similarity is often only a shared brand |
| **P3-19** Every next item seen after the same history counts as a hit (`FIX_LABELS=all`) | Estimated to remove only 2.8% of the penalties |
| **P3-26** The LightGBM ranker as the reward | The ceiling check allows it (`analysis/reward_ceiling.py`), but at best it approaches running the ranker after the model, which needs no training. Worth it only if a single model has to serve |
| **P3-20** An LLM as judge of the candidates | About 885,000 candidates to score per epoch |
| **P3-22** GRPO without the rank penalty (`RANK=0`) | Meant as an ablation of the judge, which did not help; it only redistributes the penalty among the same candidates |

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
scripts/        entry points: setup, environment, S0 to S6
train/          SFT and GRPO wrappers, checkpoint tools, rollout benchmarks
eval/           exact evaluation and dumps (GPU)
baselines/      two-stage traditional recommender
analysis/       figures and tables from saved results (CPU)
tests/          CPU tests on tiny random models
docs/           detailed analysis of standard GRPO
serve/          SGLang serving and baselines, see serve/README.md
results/        runs/  eval/  dumps/  figures/  serve/  env/  analysis/  traditional/
```

| Path | Purpose |
|---|---|
| `train/run_sft.py` | SFT wrapper: resumable, computes logits only where there are labels |
| `train/run_grpo.py` | GRPO wrapper: resumable, shared prompts, per-step logging, evaluates every checkpoint |
| `train/anchor.py` | Out-of-rollout anchor: which items are drawn, and the loss |
| `train/labels.py` | Corrected reward labels (`FIX_LABELS=own` or `all`), and the reward without the rank penalty (`RANK=0`) |
| `train/judge.py` | Partial credit from a co-purchase table (`JUDGE=0.3`) |
| `baselines/run_traditional.py`, `analysis/compare_traditional.py` | Traditional two-stage recommender, and its comparison with the generative models |
| `train/sdpo.py` | Softmax DPO: the loss, and random or rollout negatives (`SDPO=1`, `NEG=beam`) |
| `baselines/fifth_channel.py` | Four traditional channels against the same plus a generative one |
| `baselines/rerank_generative.py` | The same ranker on the candidates of SFT, GRPO and S-DPO |
| `baselines/ranker_features.py` | Rankers with and without the generative model's rank as a feature |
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
| `analysis/plot_tradeoff.py` | All methods against SFT: the main table and figure |
| `analysis/analyze_negatives.py` | Whether pressure on an item in some prompts hurts it as the target of others |
| `analysis/select_judge.py`, `analysis/diagnose_judge.py`, `analysis/reward_ceiling.py` | Choosing a reward judge, why it failed, and the head gain a reward model could give at most |
| `analysis/summarize_grpo.py` | Log summary and full-epoch time estimate |
| `analysis/candidate_merge.py` | Merges GRPO and SFT candidate lists |
| `rlgr_paths.py` | All input and output locations; every script imports it |
| `tests/` | Scoring, anchor and resume, each against a reference (`python -m pytest tests`, about 5 minutes) |
| `scripts/` | Environment setup, smoke tests (`s0` to `s2`), full SFT (`s3`), full GRPO (`s4`), traditional baseline (`s5`), fifth channel (`s6`), all CPU analyses (`run_analysis.sh`) |

## Limitations

- One dataset with a small catalogue and one model size. Traditional methods are stronger here, and gains may differ at industrial scale.
- Several runs have one training seed; the main table states the number. GRPO on corrected labels has seed 1 only.
- The anchor and the runs without penalties use the upstream reward labels. GRPO behaves almost the same with both label sets (first two rows of the main table), but the anchor still has to be repeated on corrected labels.
- Pressure on items and the judge's effect on penalties are estimated from the SFT model's top 16 on 2,000 training rows, not from the rollouts of the runs.
- GRPO hyperparameters follow the published configuration (one epoch, learning rate 1e-5, 32 prompts per step, 16 candidates, KL coefficient 1e-3, gradient clipping at 0.3) and were not tuned. S-DPO uses beta 1 and learning rate 1e-5 as published, for one epoch instead of three.
- Better Rankers uses Qwen2.5-1.5B-Instruct and reports a larger recall loss (about 5.1 points), so its numbers are a reference point, not a like-for-like comparison.
- 15 pairs of items share a SID in the released data. They are kept as is and counted as one SID.
- The evaluation prompt follows the official script, whose wording differs from the SFT training prompt.

## Acknowledgements

Built on [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) (Apache-2.0), which provides the data splits, SIDs, and SFT and GRPO training code. The upstream code is cloned at setup and not redistributed here. S-DPO follows [Chen et al.](https://arxiv.org/abs/2406.09215); the anchor follows [Better Rankers, Worse Retrievers](https://arxiv.org/pdf/2611.22838).
