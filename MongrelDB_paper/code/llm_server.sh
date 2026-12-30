#!/bin/bash
# Fixed LLM for Experiment 2 on port 58081 (loopback only).
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT"
exec "${LLAMA_SERVER_BIN:-llama-server}" -m models/Qwen3-4B-Instruct-2507-Q6_K.gguf --host 127.0.0.1 --port 58081 -ngl 99 -c 32768 -np 8 -t 6 --seed 0 --temp 0 --no-webui
