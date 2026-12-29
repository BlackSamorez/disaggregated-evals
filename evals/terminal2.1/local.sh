#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
ref=${TERMINAL21_HOME:-"$HOME/llm-refill/evals/terminal2.1"}
assets=${ODP_ASSETS:-"$here/../../.cache/assets"}
exec "$ref/.venv/bin/python" "$here/run.py" --tasks "$ref/.cache/tasks/terminal-bench-2-1" \
    --server "$assets/bin/llama-server" --decoder "$assets/decoder.gguf" --prefiller "$assets/prefiller.gguf" "$@"
