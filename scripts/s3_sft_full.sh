#!/usr/bin/env bash
# S3: full Office SFT baseline. Upstream settings (batch 1024, lr 3e-4, up to 10 epochs, early stopping on
# validation loss) on one GPU through gradient accumulation. Then exact evaluation on valid and test.
set -euo pipefail
source "$(dirname "$0")/env.sh"
BASE="${BASE:-Qwen/Qwen2.5-0.5B}"
OUT="$ROOT/out/sft_full"
KEEP="$ROOT/ckpt/sft_full"   # persistent copy in home (about 1 GB); out/ may be on pod-local disk
[ -e "$KEEP" ] && { echo "$KEEP already exists; move it away before retraining"; exit 1; }
cd "$REPO"
python sft.py --base_model "$BASE" --sample "${SAMPLE:--1}" --num_epochs "${EPOCHS:-10}" \
  --batch_size 1024 --micro_batch_size "${MICRO:-16}" --category "$C" \
  --train_file "$D/train/$F.csv" --eval_file "$D/valid/$F.csv" \
  --sid_index_path "$D/index/$C.index.json" --item_meta_path "$D/index/$C.item.json" \
  --output_dir "$OUT" 2>&1 | tee "$ROOT/results/s3_sft_full.log"

# Copy through a temporary name so that an interrupted or over-quota copy is never mistaken for a good one.
mkdir -p "$ROOT/ckpt"
rm -rf "$KEEP.tmp"
if cp -r "$OUT/final_checkpoint" "$KEEP.tmp" && mv "$KEEP.tmp" "$KEEP"; then
  echo "saved to $KEEP"
else
  rm -rf "$KEEP.tmp"
  echo "WARNING: could not copy to home (quota?). The only copy is $OUT/final_checkpoint"
fi
for SPLIT in valid test; do
  python "$ROOT/eval_exact.py" --ckpt "$OUT/final_checkpoint" --tag sft_full --split "$SPLIT" --limit "${LIMIT:-0}"
done
