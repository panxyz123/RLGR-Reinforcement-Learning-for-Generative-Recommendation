# 今晚的运行手册（12/15）

先在 Mac 上把这个目录推到 GitHub，再在 DSMLP pod 里 clone。

## 每次进新 pod

```bash
cd RLGR
bash scripts/setup.sh        # clone MiniOneRec（固定 commit）、建 venv、装依赖
source scripts/env.sh        # 激活环境
```

venv、HF 缓存和官方 checkpoint 放在 `/tmp/rlgr`，避开 home 配额，pod 重启后要重跑 `setup.sh`。
想换位置：先 `export RLGR_SCRATCH=/别的路径`。训练产出在 `out/`，日志和指标在 `results/`。

## 顺序

| 步骤 | 命令 | 过关条件 |
|---|---|---|
| S0 评估链路 | `bash scripts/s0_eval_official.sh` | `calc.py` 最后一行（非法 SID 数）为 0；精确打分的 hit@10 与 beam 接近 |
| S1 SFT 冒烟 | `bash scripts/s1_sft_smoke.sh` | loss 下降；`valid_sid_mass` 明显大于 0 |
| S2 GRPO 冒烟 | `bash scripts/s2_grpo_smoke.sh` | 不爆显存；`frac_groups_zero_variance` 不是每步都为 1 |

S2 结束会打印每步秒数、rollout 占比、显存峰值和完整 1 epoch 的估计时间，用它决定 S4 怎么跑。

## 出问题时

- **S2 爆显存**：`TB=32 ACC=16 bash scripts/s2_grpo_smoke.sh`，每步仍是 32 个 prompt，G 不变。
- **S1 爆显存**：`MICRO=8 bash scripts/s1_sft_smoke.sh`
- **S2 的零方差一直是 1**：S1 只训了很少数据，先 `SAMPLE=8000 bash scripts/s1_sft_smoke.sh` 再重跑 S2。
- **home 配额满**：删 `out/sft_smoke/checkpoint-*`，只留 `final_checkpoint`。

## 评估口径（冻结）

`eval_exact.py` 对全部 3,444 个不重复 SID 精确打分（3,459 个 item，15 对共用 SID，沿用官方）。
test 全量 4,866 条，prompt 与官方 `evaluate.py` 相同。结果追加到 `results/eval.jsonl`。
