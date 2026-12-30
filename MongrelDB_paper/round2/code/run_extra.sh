#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT/round2"
export OMP_NUM_THREADS=2 LANCE_LOG=error
P=../.venv/bin/python
for s in 0 1 2; do nice $P code/identity.py mongreldb $s | grep -v WARN | tail -1; done
for s in 1 2 3; do nice $P code/churn.py lancedb_pinned $s 20 2>&1 | grep -v WARN; nice $P code/hybrid.py sqlitevec_part fiqa $s scoped 2>&1 | grep -v WARN; done
echo ALLDONE

