#!/usr/bin/env bash
# S0: validate the evaluation pipeline with the official Office checkpoint.
set -euo pipefail
source "$(dirname "$0")/env.sh"
N="${N:-50}"
CK="$RLGR_SCRATCH/official"
hf download kkknight/MiniOneRec --include "Office_ckpt/*" --local-dir "$CK"
head -n $((N + 1)) "$D/test/$F.csv" > "$RLGR_SCRATCH/test_$N.csv"
cd "$REPO"
# Official constrained beam search. The last line of calc.py is the invalid SID count (CC) and should be 0
python evaluate.py --base_model "$CK/Office_ckpt" --info_file "$D/info/$F.txt" --category "$C" \
  --test_data_path "$RLGR_SCRATCH/test_$N.csv" --result_json_data "$RLGR_SCRATCH/beam_$N.json" \
  --batch_size 4 --num_beams 50 --max_new_tokens 16 --length_penalty 0.0
python calc.py --path "$RLGR_SCRATCH/beam_$N.json" --item_path "$D/info/$F.txt"
# Exact full-catalogue scoring on the same N rows; hit@10 should be close to the result above
python "$ROOT/eval/eval_exact.py" --ckpt "$CK/Office_ckpt" --tag official_office --limit "$N"
