#!/bin/bash
# Runs the Experiment 1 matrix sequentially. Finished runs are skipped.
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=8 LANCE_CPU_THREADS=8
for seed in 1 2 3; do for level in none low high; do for s in mongreldb pgvector lancedb qdrant sqlitevec; do
  echo "== $(date +%T) $s $level $seed"; nice -n 10 .venv/bin/python code/exp1.py $s $seed $level || echo "FAILED $s $level $seed"
done; done; done
# side configurations
for level in none high; do
  nice -n 10 .venv/bin/python code/exp1.py mongreldb 1 $level --mode auth || echo FAILED
  nice -n 10 .venv/bin/python code/exp1.py pgvector 1 $level --mode auth || echo FAILED
  nice -n 10 .venv/bin/python code/exp1.py qdrant 1 $level --mode default || echo FAILED
done
echo EXP1_DONE
