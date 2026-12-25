#!/usr/bin/env bash
# Start llama-server for one model from experiment/models.json and wait until it answers.
# Usage: scripts/serve.sh MODEL [BIN_DIR] [MODEL_DIR]
set -euo pipefail
model=$1 bin=${2:-$HOME/llama-bin} models=${3:-$HOME/models}
if [ -f /tmp/llama-server.pid ]; then
  old=$(cat /tmp/llama-server.pid)
  kill "$old" 2>/dev/null || true
  while kill -0 "$old" 2>/dev/null; do sleep 0.2; done
fi
# The binary looks for its libraries where it was built, which is not where a cached copy lives.
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
setsid nohup "$bin/llama-server" -m "$models/$model.gguf" --alias "$model" --port 8080 -c 8192 -np 1 --jinja \
  < /dev/null > /tmp/llama-server.log 2>&1 &
echo $! > /tmp/llama-server.pid
for _ in $(seq 120); do
  kill -0 "$(cat /tmp/llama-server.pid)" 2>/dev/null || break
  curl -sf http://127.0.0.1:8080/health > /dev/null && exit 0
  sleep 1
done
tail -20 /tmp/llama-server.log
exit 1
