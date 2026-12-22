#!/usr/bin/env bash
# Start (or restart) the SGLang server and wait until it is healthy.
# Usage: bash serve/start_server.sh <converted checkpoint> <log tag> [shared=1|0]
# shared=1 turns on SGLang's shared-context attention for beams (the prompt KV is read once per beam group).
set -uo pipefail
MODEL=$1 TAG=$2 SHARED=${3:-1}
[ -e "$MODEL" ] && MODEL=$(realpath "$MODEL")
cd "$(dirname "$0")/.."
source serve/env_serve.sh
pkill -f sglang.launch_server && sleep 5
mkdir -p results/serve
LOG=results/serve/serve_server_${TAG}.log
SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION=$SHARED nohup python -m sglang.launch_server --model-path "$MODEL" \
  --attention-backend flashinfer --port 30000 > "$LOG" 2>&1 &
PID=$!
until curl -s localhost:30000/health > /dev/null; do
  kill -0 $PID 2>/dev/null || { echo "server died, see $LOG"; tail -20 "$LOG"; exit 1; }
  sleep 5
done
echo "server ready: $MODEL (shared context $SHARED), log $LOG"
