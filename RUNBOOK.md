# Smoke-Test Runbook (12/15)

Push this directory to GitHub from the Mac, then clone it inside the DSMLP pod.

## In every new pod

```bash
cd RLGR
bash scripts/setup.sh        # clone MiniOneRec (pinned commit), create the venv, install dependencies
source scripts/env.sh        # activate the environment
```

The venv, HF cache and official checkpoint live in `/tmp/rlgr` to avoid the home quota. Rerun `setup.sh` after a pod restart.
To use another location, run `export RLGR_SCRATCH=/other/path` first. Training outputs go to `out/`; logs and metrics go to `results/`.

## Order

| Step | Command | Pass condition |
|---|---|---|
| S0 Evaluation pipeline | `bash scripts/s0_eval_official.sh` | Last line of `calc.py` (invalid SID count) is 0; exact hit@10 is close to beam hit@10 |
| S1 SFT smoke test | `bash scripts/s1_sft_smoke.sh` | Loss drops; `valid_sid_mass` is clearly above 0 |
| S2 GRPO smoke test | `bash scripts/s2_grpo_smoke.sh` | No out-of-memory error; `frac_groups_zero_variance` is not 1 at every step |

S2 ends by printing seconds per step, rollout share, peak GPU memory and the estimated time for one full epoch. Use these to decide how to run S4.

## Troubleshooting

- **S2 runs out of memory**: `TB=32 ACC=16 bash scripts/s2_grpo_smoke.sh`. This keeps 32 prompts per step and leaves G unchanged.
- **S1 runs out of memory**: `MICRO=8 bash scripts/s1_sft_smoke.sh`
- **S2 zero-variance fraction stays at 1**: S1 saw very little data. Run `SAMPLE=8000 bash scripts/s1_sft_smoke.sh`, then rerun S2.
- **Home quota is full**: delete `out/sft_smoke/checkpoint-*` and keep only `final_checkpoint`.

## Evaluation protocol (frozen)

`eval_exact.py` scores all 3,444 unique SIDs exactly (3,459 items; 15 pairs share a SID, as in the official release).
The full test split has 4,866 rows, with the same prompt as the official `evaluate.py`. Results are appended to `results/eval.jsonl`.
