#!/usr/bin/env bash
# Rerun every CPU analysis the README quotes and save the full printed output to results/analysis/. About two minutes.
# Reads only files in results/ and the MiniOneRec data: run setup.sh first, or set REPO_DIR=<MiniOneRec>.
# The README names, under each section, the output file its numbers come from.
set -euo pipefail
source "$(dirname "$0")/env.sh"
DATA="${REPO_DIR:-$REPO}"
RUNS="grpo_base grpo_base_seed1 grpo_miss05"
save() {  # save <output name> <script> <arguments>
  echo "$1"
  python "$ROOT/analysis/$2.py" "${@:3}" | sed "s#$ROOT/##" > "$RES_ANALYSIS/$1.txt"
}
# Changes over training, and by popularity of the target
for R in $RUNS grpo_main_only grpo_pop05; do
  save "curves_$R" plot_curves --run "$R"
  save "dynamics_$R" analyze_dynamics --run "$R" --repo "$DATA"
done
# Paired differences between checkpoints
E=grpo_base_s1728 E1=grpo_base_seed1_s1728
save compare_runs compare_runs --repo "$DATA" \
  "$E:sft_full" "$E1:sft_full" "$E+$E1:sft_full" "$E1:$E" "grpo_base_s346+grpo_base_seed1_s346:sft_full" "grpo_miss05_s1728:$E" "grpo_main_only_s1217:$E" "grpo_main_only_s1217:sft_full" \
  grpo_base_s865:sft_full grpo_base_seed1_s865:sft_full grpo_pop05_s865:sft_full grpo_pop05_s865:grpo_base_s865 grpo_pop05_s865:grpo_base_seed1_s865 \
  interp_a0.25:sft_full "interp_a0.25:$E"
save compare_runs_valid compare_runs --repo "$DATA" --split valid "$E:sft_full" "$E1:sft_full" interp_a0.25:sft_full
save candidate_merge candidate_merge
save tradeoff plot_tradeoff
# Exposure, probability mass, learning signal, logs, labels
save analyze_exposure analyze_exposure --repo "$DATA"
save analyze_mass analyze_mass --repo "$DATA" --runs $RUNS
for R in grpo_base grpo_base_seed1; do save "analyze_training_$R" analyze_training --run "$R" --repo "$DATA"; done
save analyze_run_logs analyze_run_logs --repo "$DATA"
save analyze_reward_labels analyze_reward_labels --repo "$DATA"
# P2-16: runs without penalties, once their checkpoints are evaluated
if ls "$ROOT"/results/eval/ranks_grpo_miss0_seed1_s346_test_*.npz > /dev/null 2>&1; then
  save analyze_no_penalty analyze_no_penalty --repo "$DATA"
fi
echo "saved to $RES_ANALYSIS"
