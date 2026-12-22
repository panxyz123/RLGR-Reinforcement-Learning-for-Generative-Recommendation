#!/usr/bin/env bash
# S2: GRPO smoke test, about 19 steps with 32 prompts per step (TB / 16 * ACC). If out of memory: TB=32 ACC=16.
set -euo pipefail
source "$(dirname "$0")/env.sh"
CKPT="${CKPT:-$ROOT/out/sft_smoke/final_checkpoint}"
cd "$REPO"
python "$ROOT/train/run_grpo.py" --model_path "$CKPT" --sample "${SAMPLE:-200}" \
  --train_batch_size "${TB:-64}" --gradient_accumulation_steps "${ACC:-8}" \
  --num_generations 16 --beam_search True --reward_type ranking \
  --sync_ref_model False --test_during_training False \
  --learning_rate 1e-5 --beta 1e-3 --category "$C" \
  --train_file "$D/train/$F.csv" --eval_file "$D/valid/$F.csv" --info_file "$D/info/$F.txt" \
  --sid_index_path "$D/index/$C.index.json" --item_meta_path "$D/index/$C.item.json" \
  --output_dir "$ROOT/out/grpo_smoke" --save_steps 100000 \
  --log_jsonl "$RES_RUNS/s2_grpo_smoke.jsonl" 2>&1 | tee "$RES_RUNS/s2_grpo_smoke.log"
python "$ROOT/analysis/summarize_grpo.py" "$RES_RUNS/s2_grpo_smoke.jsonl"
