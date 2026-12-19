# Serving the RLGR models with SGLang beam search

Serves the SFT and GRPO checkpoints with SGLang's native generative-retrieval beam search (SGLang >= 1.0.0: `beam_width`
request parameter, catalogue trie on the GPU, prompt KV shared across beams). Questions:

1. Does SGLang's beam search return what the exact full-catalogue ranking (`eval_exact.py`) says, and how much recall does
   each beam width keep?
2. How much traffic does each beam width sustain under a p95 latency target?
3. What does GRPO's recall loss cost in serving: how much wider must the beam be to match SFT recall, and how much
   capacity does that take?

Run nothing here while a training job shares the GPU: latency numbers would be meaningless.

## Steps

Driver 580 or newer is needed (RTX PRO 6000 pods; not A5000 pods with driver 535).

```bash
# G0. Serving environment, separate from the training venv and from other projects' SGLang environments
uv venv /tmp/rlgr-serve/venv -p 3.12 && source /tmp/rlgr-serve/venv/bin/activate
uv pip install "sglang==1.0.0.*" pandas
python -c "import sglang, torch; print(sglang.__version__, torch.__version__, torch.cuda.get_device_name())"

# G1. Convert checkpoints (training venv), into /tmp to spare the home quota
source scripts/env.sh
for m in sft_full grpo_base; do
  python serve/convert_for_sglang.py --src ckpt/$m --dst /tmp/rlgr/serve_ckpt/$m --index $REPO/data/Amazon/index/$C.index.json
done
# The converted model must rank like the original: exact evaluation of the first 500 test rows
python eval_exact.py --ckpt /tmp/rlgr/serve_ckpt/sft_full --tag sft_full_sglang --limit 500 --out /tmp/rlgr/conv_check
python - <<'P'
import numpy as np
a = np.load("results/ranks_sft_full_test_4866.npz")["rank"][:500]
b = np.load("/tmp/rlgr/conv_check/ranks_sft_full_sglang_test_500.npz")["rank"]
print("identical ranks", (a == b).mean(), "same hit@10", ((a <= 10) == (b <= 10)).mean(), "same hit@500", ((a <= 500) == (b <= 500)).mean())
P

# G2. Server and a first request
source /tmp/rlgr-serve/venv/bin/activate
SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION=1 python -m sglang.launch_server \
  --model-path /tmp/rlgr/serve_ckpt/sft_full --attention-backend flashinfer --port 30000 > /tmp/rlgr/server.log 2>&1 &
python serve/bench_gr.py probe --ckpt /tmp/rlgr/serve_ckpt/sft_full --tag sft --repo $REPO

# G2/G3. Recall by beam width, checked against the exact ranks of the same model
for B in 64 128 256 512; do
  python serve/bench_gr.py quality --ckpt /tmp/rlgr/serve_ckpt/sft_full --tag sft --beam $B --n 500 \
    --exact results/ranks_sft_full_test_4866.npz --repo $REPO
done
# then restart the server on /tmp/rlgr/serve_ckpt/grpo_base and repeat with --tag grpo --exact results/ranks_grpo_base_s1728_test_4866.npz

# G4. Load test (one model; the server restarted with and without SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION=1)
python serve/bench_gr.py load --ckpt /tmp/rlgr/serve_ckpt/sft_full --tag sft_shared --beam 256 --repo $REPO \
  --qps 1 2 4 8 16 32 64 --duration 60 --slo_ms 100 300
```

## Notes

- `convert_for_sglang.py` moves the SID rows to the id layout SGLang requires and gives the codes never used in the
  first level a zero row. Those rows add exp(0) each to the full-vocabulary normalizer, so log-probabilities can move
  slightly; the G1 check measures whether ranks change.
- The 100 ms and 300 ms p95 targets are assumptions fixed before measuring, not production figures.
- Results go to `results/serve.jsonl`; also record the GPU, driver, SGLang version and server flags.
