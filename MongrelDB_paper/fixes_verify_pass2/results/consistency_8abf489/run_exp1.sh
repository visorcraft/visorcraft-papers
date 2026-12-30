#!/bin/bash
# exp1 rerun on engine 8abf489, MongrelDB only. No containers touched.
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
V="$MONGRELDB_BENCH_ROOT/fixes_verify_pass2"; cd "$V"
export FV_ROOT=$V OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=8 LANCE_CPU_THREADS=8
N=$V/results/consistency_8abf489/exp1
echo "engine $(git -C $V/src rev-parse --short HEAD) FV_ROOT=$FV_ROOT"
for seed in 1 2 3; do for level in none low high; do echo "== $(date +%T) exp1 mongreldb $seed $level"; timeout 1500 nice -n 10 $V/.venv/bin/python code/exp1.py mongreldb $seed $level --out $N || echo "FAILED exp1 $seed $level"; done; done
echo EXP1_DONE $(date +%T)
