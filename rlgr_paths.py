"""Every location the Python code reads or writes. Scripts import it instead of building paths themselves.

Code lives in folders by purpose (train, eval, baselines, analysis, serve) and results in folders by type (below). A script in one of
those folders starts with
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
so that it can import this file and the other folders. scripts/env.sh defines the same result folders for the shell.
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(ROOT, "third_party", "MiniOneRec")  # upstream code and data, cloned by scripts/setup.sh

RESULTS = os.path.join(ROOT, "results")
RUNS = os.path.join(RESULTS, "runs")        # training logs: per-step .jsonl and console .log
EVAL = os.path.join(RESULTS, "eval")        # eval.jsonl, tasks.jsonl, ranks_*.npz, candidate_merge.json
DUMPS = os.path.join(RESULTS, "dumps")      # topk_*.npz and logp_*.npz
FIGURES = os.path.join(RESULTS, "figures")  # plots
TRADITIONAL = os.path.join(RESULTS, "traditional")  # tuning record of the two-stage baseline
SERVE = os.path.join(RESULTS, "serve")      # serving benchmarks, server logs, serving environment


def output(folder, name):
    """Path of an output file, creating its folder."""
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)
