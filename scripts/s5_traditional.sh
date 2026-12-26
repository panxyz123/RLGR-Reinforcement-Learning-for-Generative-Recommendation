#!/usr/bin/env bash
# S5: two-stage traditional recommender (retrieval channels + LightGBM) on the same data, then the comparison with the
# generative models. Uses the GPU for SASRec if there is one. Safe to rerun: settings already tried are not run again.
set -euo pipefail
source "$(dirname "$0")/env.sh"
[[ "$(command -v python)" == "$RLGR_SCRATCH/venv/"* ]] || { echo "the venv is missing or not active: run  bash scripts/setup.sh  first"; exit 1; }
OUT="$ROOT/results/traditional"
mkdir -p "$OUT"
python -c 'import lightgbm' 2>/dev/null || pip install -q lightgbm==4.7.0
if ! python -c 'import lightgbm' 2>/dev/null; then  # no system libgomp: use the copy that ships with torch or scikit-learn
  LIB="$(python -c 'import glob, os, site; print(next(f for s in site.getsitepackages() for f in glob.glob(os.path.join(s, "**", "libgomp*.so*"), recursive=True)))')"
  mkdir -p "$RLGR_SCRATCH/lib" && ln -sf "$LIB" "$RLGR_SCRATCH/lib/libgomp.so.1"
  export LD_LIBRARY_PATH="$RLGR_SCRATCH/lib:${LD_LIBRARY_PATH:-}"
fi
python -c 'import lightgbm; print("lightgbm", lightgbm.__version__)'
python "$ROOT/baselines/run_traditional.py" "$@" 2>&1 | tee -a "$OUT/run.log"
[ $# -gt 0 ] && exit 0
python "$ROOT/analysis/compare_traditional.py" | tee "$RES_ANALYSIS/compare_traditional.txt"
