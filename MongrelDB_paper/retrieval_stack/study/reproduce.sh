#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export FV_ROOT="$(dirname "$PWD")/dev"
export CARGO_TARGET_DIR="$(dirname "$PWD")/cargo_target" CARGO_NET_OFFLINE=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p cache
for step in build common collect graph diversity sparse latency evaluate fusion shortlist costcheck native confirm feedback timing; do
    ../.venv/bin/python -u "$step.py"
done
../.venv/bin/python -u timing.py warm
for step in rerank verify_ce single online report validate; do
    ../.venv/bin/python -u "$step.py"
done
