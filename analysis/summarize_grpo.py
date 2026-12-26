"""Summarize a GRPO log and extrapolate the time for one full epoch. Usage: python analysis/summarize_grpo.py log.jsonl"""
import json
import sys

FULL_STEPS = 1728  # 55,290 RL prompts in the full Office set / 32 per step

rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
assert rows, "log is empty"
body = rows[2:] or rows  # skip the first two warm-up steps
mean = lambda k: sum(r[k] for r in body) / len(body)
step = mean("rollout_time") + mean("train_step_time")
print(f"steps {len(rows)}")
if "sdpo_win" in body[0]:
    print(f"target ranked above all negatives {body[0]['sdpo_win']:.3f} -> {rows[-1]['sdpo_win']:.3f}  margin over SFT last {rows[-1]['sdpo_margin']:.2f}")
else:
    print(f"frac_groups_zero_variance {mean('frac_groups_zero_variance'):.3f}")
    print(f"reward_mean {mean('reward_mean'):.4f}  kl_to_sft last {rows[-1]['kl_to_sft']:.2e}")
print(f"sec/step {step:.2f}  rollout share {mean('rollout_time') / step:.1%}")
print(f"gpu_mem_peak {max(r['gpu_mem_peak'] for r in rows):.2f} GiB")
print(f"full epoch estimate {step * FULL_STEPS / 3600:.1f} h")
