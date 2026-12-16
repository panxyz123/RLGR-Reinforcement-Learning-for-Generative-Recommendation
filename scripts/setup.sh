#!/usr/bin/env bash
# 克隆固定 commit 的 MiniOneRec，建 venv，装最小依赖。可重复执行。
set -euo pipefail
source "$(dirname "$0")/env.sh"
COMMIT=0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1
mkdir -p "$RLGR_SCRATCH" "$ROOT/third_party"
python3 -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,13), sys.version'
[ -d "$REPO/.git" ] || git clone https://github.com/AkaliKong/MiniOneRec.git "$REPO"
git -C "$REPO" checkout -q "$COMMIT"
[ -d "$RLGR_SCRATCH/venv" ] || python3 -m venv "$RLGR_SCRATCH/venv"
source "$RLGR_SCRATCH/venv/bin/activate"
# torch 2.8.0（CUDA 12.8）才带 Blackwell（sm_120）的 kernel，2.6.0 没有。
# 不用官方 requirements.txt：里面混了 cu118 和 cu12 的包。
pip install -q torch==2.8.0 transformers==4.57.1 trl==0.24.0 accelerate==1.10.1 \
  datasets==4.2.0 bitsandbytes==0.48.1 "huggingface-hub==0.35.3" \
  "numpy<2.3" pandas scikit-learn fire wandb tqdm
{ date; nvidia-smi; df -h "$ROOT" "$RLGR_SCRATCH"; pip freeze; } > "$ROOT/results/env_$(date +%m%d_%H%M).txt"
python - <<'P'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "看不到 GPU"
p = torch.cuda.get_device_properties(0)
x = torch.randn(64, 64, device="cuda"); (x @ x).sum().item()  # 这张卡没有对应 kernel 时在这里就报错
print(p.name, f"{p.total_memory/2**30:.1f} GiB", "bf16", torch.cuda.is_bf16_supported(including_emulation=False))
P
df -h "$ROOT" "$RLGR_SCRATCH"
