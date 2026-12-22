#!/usr/bin/env bash
# S3: full Office SFT baseline. Upstream settings (batch 1024, lr 3e-4, up to 10 epochs, early stopping on
# validation loss) on one GPU through gradient accumulation. Then exact evaluation on valid and test.
# Safe to rerun: it resumes from the last checkpoint, also in a new pod, and skips training once the model is saved.
set -euo pipefail
source "$(dirname "$0")/env.sh"
BASE="${BASE:-Qwen/Qwen2.5-0.5B}"
OUT="$ROOT/out/sft_full"
KEEP="$ROOT/ckpt/sft_full"   # persistent copy in home (about 1 GB); out/ may be on pod-local disk
STATE="$ROOT/ckpt/sft_full_state"   # resume state in home (about 4 GB while training)
cd "$REPO"
if [ ! -e "$KEEP" ]; then
python "$ROOT/train/run_sft.py" --state_dir "$STATE" --base_model "$BASE" --sample "${SAMPLE:--1}" --num_epochs "${EPOCHS:-10}" \
  --batch_size 1024 --micro_batch_size "${MICRO:-16}" --category "$C" \
  --train_file "$D/train/$F.csv" --eval_file "$D/valid/$F.csv" \
  --sid_index_path "$D/index/$C.index.json" --item_meta_path "$D/index/$C.item.json" \
  --output_dir "$OUT" 2>&1 | tee -a "$RES_RUNS/s3_sft_full.log"

# Copy through a temporary name so that an interrupted or over-quota copy is never mistaken for a good one.
mkdir -p "$ROOT/ckpt"
rm -rf "$KEEP.tmp"
rm -rf "$STATE/last"         # training is done; free the optimizer state first
if cp -r "$OUT/final_checkpoint" "$KEEP.tmp" && mv "$KEEP.tmp" "$KEEP"; then
  rm -rf "$STATE"
  echo "saved to $KEEP"
else
  rm -rf "$KEEP.tmp"
  echo "ERROR: could not copy to home (quota?). The only copy is $OUT/final_checkpoint"
  exit 1
fi
fi
for SPLIT in valid test; do
  python "$ROOT/eval/eval_exact.py" --ckpt "$KEEP" --tag sft_full --split "$SPLIT" --limit "${LIMIT:-0}"
done
