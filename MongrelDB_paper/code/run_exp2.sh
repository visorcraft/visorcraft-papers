#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=8
for s in oracle mongreldb pgvector lancedb qdrant sqlitevec; do
  echo "== $(date +%T) $s"; nice -n 10 .venv/bin/python code/exp2_retrieve.py $s || echo "FAILED $s"
done
.venv/bin/python code/exp2_answer.py && echo EXP2_DONE
