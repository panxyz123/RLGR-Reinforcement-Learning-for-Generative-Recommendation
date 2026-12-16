#!/usr/bin/env bash
# S0：用官方 Office checkpoint 验证评估链路。
set -euo pipefail
source "$(dirname "$0")/env.sh"
N="${N:-50}"
CK="$RLGR_SCRATCH/official"
hf download kkknight/MiniOneRec --include "Office_ckpt/*" --local-dir "$CK"
head -n $((N + 1)) "$D/test/$F.csv" > "$RLGR_SCRATCH/test_$N.csv"
cd "$REPO"
# 官方约束 beam；calc.py 最后一行是非法 SID 数（CC），应为 0
python evaluate.py --base_model "$CK/Office_ckpt" --info_file "$D/info/$F.txt" --category "$C" \
  --test_data_path "$RLGR_SCRATCH/test_$N.csv" --result_json_data "$RLGR_SCRATCH/beam_$N.json" \
  --batch_size 4 --num_beams 50 --max_new_tokens 16 --length_penalty 0.0
python calc.py --path "$RLGR_SCRATCH/beam_$N.json" --item_path "$D/info/$F.txt"
# 同样 N 条的全库精确打分，hit@10 应与上面接近
python "$ROOT/eval_exact.py" --ckpt "$CK/Office_ckpt" --tag official_office --limit "$N"
