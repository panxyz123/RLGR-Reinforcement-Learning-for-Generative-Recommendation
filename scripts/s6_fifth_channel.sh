#!/usr/bin/env bash
# S6: generative models as a fifth retrieval channel. Saves the top 500 of each checkpoint on validation and test (GPU, about
# 20 minutes per checkpoint and split; existing files are kept), then compares four and five channels.
# Usage: bash scripts/s6_fifth_channel.sh sft_full=ckpt/sft_full grpo_own_seed1=ckpt/grpo_own_seed1 sdpo_seed1=ckpt/sdpo_seed1
set -euo pipefail
source "$(dirname "$0")/env.sh"
[[ "$(command -v python)" == "$RLGR_SCRATCH/venv/"* ]] || { echo "the venv is missing or not active: run  bash scripts/setup.sh  first"; exit 1; }
[ $# -gt 0 ] || { echo "give at least one tag=checkpoint"; exit 1; }
cd "$ROOT"
for X in "$@"; do  # check everything before the slow part
  for S in valid test; do
    [ -f "results/dumps/topk_${X%%=*}_${S}_4866.npz" ] || [ -f "${X#*=}/config.json" ] || { echo "missing checkpoint ${X#*=}"; exit 1; }
  done
done
python -c 'import lightgbm' 2>/dev/null || pip install -q lightgbm==4.7.0
python -c 'import lightgbm'  # stop here, not after the dumps, if it does not load
TAGS=()
for X in "$@"; do
  TAGS+=("${X%%=*}")
  for S in valid test; do
    [ -f "results/dumps/topk_${X%%=*}_${S}_4866.npz" ] || python eval/dump_topk.py --ckpt "${X#*=}" --tag "${X%%=*}" --split "$S"
  done
done
python baselines/fifth_channel.py "${TAGS[@]}" | tee "$RES_ANALYSIS/fifth_channel.txt"
