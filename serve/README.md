# Serving the RLGR models with SGLang beam search

Serves the SFT and GRPO checkpoints with SGLang's native generative-retrieval beam search (SGLang >= 1.0.0: `beam_width`
request parameter, catalogue trie on the GPU, prompt KV shared across beams). Questions:

1. Does SGLang's beam search return what the exact full-catalogue ranking (`eval/eval_exact.py`) says, and how much recall does
   each beam width keep?
2. How much traffic does each beam width sustain under a p95 latency target?
3. What does GRPO's recall loss cost in serving: how much wider must the beam be to match SFT recall, and how much
   capacity does that take?

Run nothing here while a training job shares the GPU: latency numbers would be meaningless.

## Setup on a new pod

Needs a driver >= 580 (RTX PRO 6000 pods; not A5000 pods with driver 535). Everything below lives in `/tmp`, so a new pod
repeats these steps.

```bash
cd ~/RLGR && git pull
# 1. Converted checkpoints (training venv), into /tmp to spare the home quota
bash scripts/setup.sh && source scripts/env.sh
for m in sft_full grpo_base; do
  [ -d /tmp/rlgr/serve_ckpt/$m ] || python serve/convert_for_sglang.py --src ckpt/$m --dst /tmp/rlgr/serve_ckpt/$m \
    --index third_party/MiniOneRec/data/Amazon/index/Office_Products.index.json
done
deactivate
# 2. Serving venv with SGLang 1.0 and a CUDA 13.0 nvcc for FlashInfer's kernel builds
bash serve/setup_serve.sh
source serve/env_serve.sh            # in every new shell
```

The first server start compiles FlashInfer kernels for several minutes; the compiled kernels are cached under `~/.cache/sglang` (home), so later pods start faster.

## Check the conversion (once)

```bash
source scripts/env.sh
python eval/eval_exact.py --ckpt /tmp/rlgr/serve_ckpt/sft_full --tag sft_full_sglang --limit 500 --out /tmp/rlgr/conv_check
python - <<'P'
import numpy as np
a = np.load("results/eval/ranks_sft_full_test_4866.npz")["rank"][:500]
b = np.load("/tmp/rlgr/conv_check/ranks_sft_full_sglang_test_500.npz")["rank"]
print("identical ranks", (a == b).mean(), "same hit@10", ((a <= 10) == (b <= 10)).mean(), "same hit@500", ((a <= 500) == (b <= 500)).mean())
P
```

Measured: hit@10 and hit@500 agree on all 500 sequences; 35% of exact ranks are identical. The codes never used in the
first level get a zero row, and their exp(0) terms in the full-vocabulary normalizer move scores slightly.

## Measurements

```bash
source serve/env_serve.sh
bash serve/start_server.sh /tmp/rlgr/serve_ckpt/sft_full sft_shared 1
python serve/bench_gr.py probe --ckpt /tmp/rlgr/serve_ckpt/sft_full --tag sft
for B in 64 128 256 512; do
  python serve/bench_gr.py quality --ckpt /tmp/rlgr/serve_ckpt/sft_full --tag sft --beam $B --n 500 \
    --exact results/eval/ranks_sft_full_test_4866.npz
done
python serve/bench_gr.py load --ckpt /tmp/rlgr/serve_ckpt/sft_full --tag sft_shared --beam 256 --qps 1 2 4 8 16 32 64
```

Results go to `results/serve/serve.jsonl`, the environment to `results/serve/serve_env.txt`, server logs to `results/serve/serve_server_*.log`.

## Baselines: transformers and vLLM

Same model, prompts, beam widths and GPU, without SGLang. Both use the original checkpoint (not the conversion) and
measure single-request latency and batched throughput; results go to `results/serve/serve.jsonl` with `engine` set.

```bash
# transformers, MiniOneRec's constrained beam search (training venv; stop the SGLang server first)
source scripts/env.sh
python serve/bench_hf.py --ckpt ckpt/sft_full --tag sft --beams 256 500

# vLLM offline beam search with a choice grammar over all SIDs (its own venv)
uv venv /tmp/rlgr-vllm/venv -p 3.12 && source /tmp/rlgr-vllm/venv/bin/activate
uv pip install vllm pandas
python serve/bench_vllm.py --ckpt ckpt/sft_full --tag sft --beams 256 500
```

`bench_hf.py` reuses MiniOneRec's `ConstrainedLogitsProcessor`: full-vocabulary log-softmax and a Python loop over beams
at every step. `bench_vllm.py` records vLLM's error instead of a time if it refuses a setting (beam width, logprob count
or grammar). Both stop after the three SID tokens, like the SGLang runs.

## Notes

- `convert_for_sglang.py` moves the SID rows to the id layout SGLang requires (token_start + depth x 256 + code), writes
  the catalogue trie and checks that SID logits are unchanged.
- `env_serve.sh` turns off DeepGEMM (FP8 only; its setup also requires nvcc >= 12.9) and points FlashInfer at the CUDA
  13.0 toolchain from wheels.
- The 100 ms and 300 ms p95 targets are assumptions fixed before measuring, not production figures.
