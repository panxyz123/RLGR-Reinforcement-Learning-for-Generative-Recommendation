# 每个脚本开头都会 source 它；新开终端时也手动 source 一次。
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROOT
# 大而可重建的东西（venv、HF 缓存、官方 ckpt）放 pod 本地盘，避开 home 配额；pod 重启后重跑 setup.sh。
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
mkdir -p "$ROOT/out" "$ROOT/results"
