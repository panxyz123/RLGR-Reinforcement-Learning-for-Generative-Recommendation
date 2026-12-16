"""汇总 GRPO 日志，外推完整 1 epoch 的时间。用法: python summarize_grpo.py log.jsonl"""
import json
import sys

FULL_STEPS = 1728  # Office 全量 55,290 个 RL prompt / 每步 32

rows = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
assert rows, "日志为空"
body = rows[2:] or rows  # 跳过前两步预热
mean = lambda k: sum(r[k] for r in body) / len(body)
step = mean("rollout_time") + mean("train_step_time")
print(f"steps {len(rows)}")
print(f"frac_groups_zero_variance {mean('frac_groups_zero_variance'):.3f}")
print(f"reward_mean {mean('reward_mean'):.4f}  kl_to_sft last {rows[-1]['kl_to_sft']:.2e}")
print(f"sec/step {step:.2f}  rollout share {mean('rollout_time') / step:.1%}")
print(f"gpu_mem_peak {max(r['gpu_mem_peak'] for r in rows):.2f} GiB")
print(f"full epoch estimate {step * FULL_STEPS / 3600:.1f} h")
