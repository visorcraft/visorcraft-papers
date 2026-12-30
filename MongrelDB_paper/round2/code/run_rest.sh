#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT/round2"
export OMP_NUM_THREADS=2 LANCE_LOG=error
P=../.venv/bin/python
for s in 1 2 3; do
 for y in mongreldb pgvector lancedb qdrant sqlitevec sqlitevec_notxn; do nice $P code/churn.py $y $s 20 2>&1 | grep -v WARN; done
 for y in mongreldb mongreldb_rls pgvector lancedb qdrant sqlitevec; do nice $P code/timetravel.py $y $s 2>&1 | grep -v WARN; done
 for y in mongreldb pgvector pgvector_iter lancedb qdrant sqlitevec; do nice $P code/underfill.py $y $s 2>&1 | grep -v WARN; done
 for y in mongreldb pgvector lancedb qdrant sqlitevec; do nice $P code/identity.py $y $((s-1)) > logs/id_${y}_$s.log 2>&1 || echo FAIL id $y; done
 for y in plain enc; do nice $P code/enc.py $y $s 2>&1; done
done
echo ALLDONE

