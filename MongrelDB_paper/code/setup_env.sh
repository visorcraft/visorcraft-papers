#!/bin/bash
set -x
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT"
(docker pull docker.io/pgvector/pgvector:pg17; docker pull docker.io/qdrant/qdrant:latest) > logs/pull.log 2>&1 &
uv venv --python 3.12 .venv
export VIRTUAL_ENV=$PWD/.venv
uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 torch || uv pip install torch
uv pip install sentence-transformers numpy pyarrow pandas requests httpx lancedb qdrant-client sqlite-vec 'psycopg[binary]' pgvector huggingface_hub pylance
uv pip freeze > results/pip_freeze.txt
wait
echo SETUP_DONE
