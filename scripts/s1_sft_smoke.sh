#!/usr/bin/env bash
# S1：SFT 冒烟。只看 loss 下降、能存能载、valid_sid_mass 上升，不看 hit@K 高低。
set -euo pipefail
source "$(dirname "$0")/env.sh"
BASE="${BASE:-Qwen/Qwen2.5-0.5B}"   # base 版，不用 Instruct
OUT="$ROOT/out/sft_smoke"
cd "$REPO"
python sft.py --base_model "$BASE" --sample "${SAMPLE:-2000}" --num_epochs 1 \
  --batch_size 128 --micro_batch_size "${MICRO:-16}" --category "$C" \
  --train_file "$D/train/$F.csv" --eval_file "$D/valid/$F.csv" \
  --sid_index_path "$D/index/$C.index.json" --item_meta_path "$D/index/$C.item.json" \
  --output_dir "$OUT" 2>&1 | tee "$ROOT/results/s1_sft_smoke.log"
python "$ROOT/eval_exact.py" --ckpt "$OUT/final_checkpoint" --tag sft_smoke --limit 200
