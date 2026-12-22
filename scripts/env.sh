# Sourced by every script; also source it manually in each new terminal.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROOT
# Large, rebuildable files (venv, HF cache, official ckpt) live on pod-local disk to avoid the home quota. Rerun setup.sh after a pod restart.
export RLGR_SCRATCH="${RLGR_SCRATCH:-/tmp/rlgr}"
export HF_HOME="$RLGR_SCRATCH/hf"
export PIP_CACHE_DIR="$RLGR_SCRATCH/pip"
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export REPO="$ROOT/third_party/MiniOneRec"
export C=Office_Products
export F="${C}_5_2016-10-2018-11"
export D="$REPO/data/Amazon"
[ -f "$RLGR_SCRATCH/venv/bin/activate" ] && source "$RLGR_SCRATCH/venv/bin/activate"
# out/ may be a symlink into $RLGR_SCRATCH, which is wiped on pod restart; recreate its target.
mkdir -p "$(readlink -m "$ROOT/out")"
# Result folders, the same as in rlgr_paths.py
export RES_RUNS="$ROOT/results/runs" RES_ENV="$ROOT/results/env" RES_ANALYSIS="$ROOT/results/analysis"
mkdir -p "$RES_RUNS" "$RES_ENV" "$RES_ANALYSIS"
