"""Baseline for serve/README.md: the same retrieval with vLLM's offline beam search, constrained to catalogue SIDs by
structured outputs (a choice grammar over all SIDs). vLLM runs beam search as one-token generate steps per beam outside
the engine core, and each step asks for 2 x beam_width logprobs, so the engine must allow that many.

Runs in its own venv (vLLM pins its own torch) on the original checkpoint. Same two measurements as bench_hf.py.
If vLLM refuses a configuration (beam width, logprob count, grammar), the error is recorded instead of a time.

Usage: python serve/bench_vllm.py --ckpt ckpt/sft_full --tag sft --beams 256 500
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rlgr_paths import REPO  # noqa: E402
from serve.bench_baselines_common import latency_row, load_prompts, save, sid_strings, throughput_row  # noqa: E402


def generated(tokens, prompt):
    """The three SID tokens of a returned beam, whether or not vLLM includes the prompt in its tokens."""
    tokens = list(tokens)
    return tokens[len(prompt):][:3] if tokens[:len(prompt)] == list(prompt) else tokens[:3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="original checkpoint (not the SGLang conversion)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--beams", type=int, nargs="+", default=[256, 500])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    a = ap.parse_args()

    import vllm
    from vllm import LLM
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import BeamSearchParams, StructuredOutputsParams

    engine = f"vllm {vllm.__version__}"
    prompts, target, sid_row = load_prompts(a.ckpt, a.repo, "test", a.n + max(a.batches) * 2)
    llm = LLM(model=a.ckpt, dtype="bfloat16", gpu_memory_utilization=a.gpu_memory_utilization,
              max_logprobs=2 * max(a.beams), enable_prefix_caching=True)
    constraint = StructuredOutputsParams(choice=sid_strings(a.repo))

    def run(batch, beam):
        params = BeamSearchParams(beam_width=beam, max_tokens=3, structured_outputs=constraint)
        return llm.beam_search([TokensPrompt(prompt_token_ids=p) for p in batch], params)

    for beam in a.beams:
        try:
            run(prompts[:1], beam)  # warm-up, and the first place an unsupported setting fails
        except Exception as e:  # noqa: BLE001
            save({"mode": "baseline_latency", "engine": engine, "tag": a.tag, "beam_width": beam,
                  "error": f"{type(e).__name__}: {e}"[:500]})
            continue
        times, hits = [], 0
        for i in range(a.n):
            t = time.perf_counter()
            out = run([prompts[i]], beam)
            times.append(time.perf_counter() - t)
            rows = {sid_row.get(tuple(generated(s.tokens, prompts[i])), -1) for s in out[0].sequences}
            hits += int(target[i]) in rows
        save(latency_row(engine, a.tag, beam, times, hits))
        for bs in a.batches:
            batch = prompts[a.n:a.n + bs]
            t = time.perf_counter()
            try:
                run(batch, beam)
                save(throughput_row(engine, a.tag, beam, bs, bs, time.perf_counter() - t))
            except Exception as e:  # noqa: BLE001
                save(throughput_row(engine, a.tag, beam, bs, bs, None, note=f"{type(e).__name__}: {e}"[:300]))
                break


if __name__ == "__main__":
    main()
