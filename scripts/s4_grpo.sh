#!/usr/bin/env bash
# S4: GRPO from the S3 baseline for one epoch (32 prompts per step, G = 16), saving every 10%.
# Each checkpoint is evaluated exactly on valid and test, then only the newest one is kept.
# Safe to rerun: it resumes from the last checkpoint, also in a new pod.
# DEFAULTS=instruct RUN=<new name> repeats the run with Qwen2.5-Instruct generation defaults in the rollouts.
# MISS=0.5 RUN=<new name> halves the penalty on candidates that miss.
# SEED=<n> RUN=<new name> repeats the run with another random seed (default 42).
# POP=<alpha> RUN=<new name> weights next-item groups by target popularity (c + 1)^-alpha after group normalization.
# MAIN_ONLY=1 RUN=<new name> trains on the next-item task only, without the auxiliary title prompts.
# ANCHOR=0.1 RUN=<new name> adds the out-of-rollout anchor (train/anchor.py); SCOPE=mixed changes which items it holds.
# FIX_LABELS=own RUN=<new name> corrects the reward labels: every row is rewarded against its own target (train/labels.py).
# FIX_LABELS=all also counts every other next item seen after the same history as a hit.
# RANK=0 with FIX_LABELS drops the rank penalty: every miss counts the same, however probable the candidate was.
# JUDGE=0.3 with FIX_LABELS=own gives misses supported by co-purchase data partial credit instead of a penalty (train/judge.py).
# SDPO=1 FIX_LABELS=own RUN=<new name> trains with softmax DPO against random negatives instead of GRPO (train/sdpo.py).
# NEG=beam with SDPO=1 takes the negatives from the policy's own rollouts instead, generated as for GRPO.
# STOP=<step> stops there for a short test; rerun without STOP to continue the same run.
# SAVE sets the checkpoint interval: a fraction of the run if below 1, otherwise a number of steps.
# BENCH=1 runs a few steps without saving or evaluating, to measure speed and memory.
set -euo pipefail
source "$(dirname "$0")/env.sh"
[[ "$(command -v python)" == "$RLGR_SCRATCH/venv/"* ]] || { echo "the venv is missing or not active: run  bash scripts/setup.sh  first"; exit 1; }
CKPT="${CKPT:-$ROOT/ckpt/sft_full}"
RUN="${RUN:-grpo_base}"
BETA="${BETA:-1e-3}"
TB="${TB:-256}"                        # rollouts per micro-batch; TB * ACC = 512 always
[ $((512 % TB)) -eq 0 ] && [ $((TB % 16)) -eq 0 ] || { echo "TB must be 16, 32, 64, 128, 256 or 512"; exit 1; }
KEEP="$ROOT/ckpt/$RUN"
STATE="$ROOT/ckpt/${RUN}_state"        # resume state in home (about 6 GB while training)
if [ "${BENCH:-0}" = 1 ]; then
  NAME="${RUN}_bench_tb$TB"
  EXTRA=(--save_steps 100000 --max_steps "${STEPS:-8}")
else
  NAME="$RUN"
  EXTRA=(--save_steps "${SAVE:-0.1}" --state_dir "$STATE" --run_name "$RUN" --eval_splits "${SPLITS:-valid,test}" --eval_limit "${LIMIT:-0}")
  [ -e "$KEEP" ] && { echo "$KEEP already exists; this run is finished"; exit 0; }
fi
if [ -n "${DEFAULTS:-}" ]; then
  [ "$RUN" != grpo_base ] || { echo "set RUN to a new name"; exit 1; }
  EXTRA+=(--rollout_defaults "$DEFAULTS")
fi
if [ "${MAIN_ONLY:-0}" = 1 ]; then
  [ "$RUN" != grpo_base ] || { echo "set RUN to a new name"; exit 1; }
  EXTRA+=(--main_task_only True)
fi
if [ -n "${SEED:-}" ]; then
  [ "$RUN" != grpo_base ] || { echo "set RUN to a new name"; exit 1; }
  EXTRA+=(--seed "$SEED")
fi
if [ -n "${POP:-}" ]; then
  [ "$RUN" != grpo_base ] || { echo "set RUN to a new name"; exit 1; }
  EXTRA+=(--pop_alpha "$POP")
fi
if [ -n "${MISS:-}" ]; then
  [ "$RUN" != grpo_base ] || { echo "set RUN to a new name"; exit 1; }
  EXTRA+=(--miss_weight "$MISS")
fi
if [ -n "${ANCHOR:-}" ]; then
  [ "$RUN" != grpo_base ] || { echo "set RUN to a new name"; exit 1; }
  EXTRA+=(--anchor "$ANCHOR" --anchor_scope "${SCOPE:-near}")
fi
if [ -n "${FIX_LABELS:-}" ]; then
  [ "$RUN" != grpo_base ] || { echo "set RUN to a new name"; exit 1; }
  EXTRA+=(--fix_labels "$FIX_LABELS")
fi
if [ "${RANK:-1}" = 0 ]; then
  [ -n "${FIX_LABELS:-}" ] || { echo "RANK=0 needs FIX_LABELS"; exit 1; }
  EXTRA+=(--rank_penalty False)
fi
if [ -n "${JUDGE:-}" ]; then
  [ "${FIX_LABELS:-}" = own ] || { echo "JUDGE needs FIX_LABELS=own"; exit 1; }
  EXTRA+=(--judge "$JUDGE")
fi
[ "${SDPO:-0}" = 1 ] && EXTRA+=(--sdpo True)
if [ -n "${NEG:-}" ]; then
  [ "${SDPO:-0}" = 1 ] || { echo "NEG needs SDPO=1"; exit 1; }
  EXTRA+=(--sdpo_negatives "$NEG")
fi
[ -n "${STOP:-}" ] && EXTRA+=(--stop_at "$STOP")
OUT="$ROOT/out/$NAME"
cd "$REPO"
python "$ROOT/train/run_grpo.py" --model_path "$CKPT" --sample "${SAMPLE:--1}" \
  --train_batch_size "$TB" --gradient_accumulation_steps $((512 / TB)) --optim adamw_torch \
  --num_generations 16 --beam_search True --reward_type ranking \
  --sync_ref_model False --test_during_training False \
  --learning_rate 1e-5 --beta "$BETA" --category "$C" \
  --train_file "$D/train/$F.csv" --eval_file "$D/valid/$F.csv" --info_file "$D/info/$F.txt" \
  --sid_index_path "$D/index/$C.index.json" --item_meta_path "$D/index/$C.item.json" \
  --output_dir "$OUT" --log_jsonl "$RES_RUNS/$NAME.jsonl" "${EXTRA[@]}" 2>&1 | tee -a "$RES_RUNS/$NAME.log"
python "$ROOT/analysis/summarize_grpo.py" "$RES_RUNS/$NAME.jsonl"
[ "${BENCH:-0}" = 1 ] && exit 0
if [ -n "${STOP:-}" ]; then
  echo "stopped at step $STOP; resume state kept in $STATE"
  exit 0
fi

rm -rf "$STATE" "$KEEP.tmp"            # training is done; free the optimizer state first
python "$ROOT/train/shrink_ckpt.py" "$OUT/final_checkpoint" "$KEEP.tmp" && mv "$KEEP.tmp" "$KEEP"
echo "saved to $KEEP"
