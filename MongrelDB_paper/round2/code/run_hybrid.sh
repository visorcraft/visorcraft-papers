#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT/round2"
export OMP_NUM_THREADS=2 LANCE_LOG=error RUST_LOG=error
P=../.venv/bin/python
for s in 1 2 3; do for y in mongreldb pgvector lancedb qdrant sqlitevec; do nice $P code/hybrid.py $y fiqa $s scoped 2>&1 | grep -v WARN; done; done
for d in scifact fiqa; do for y in mongreldb mongreldb_v1 pgvector lancedb qdrant sqlitevec; do nice $P code/hybrid.py $y $d 0 full 2>&1 | grep -v WARN; done; done
echo ALLDONE

