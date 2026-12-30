#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
B="$MONGRELDB_BENCH_ROOT/retrieval_stack"; cd "$B/bench"
mkdir -p tuneroot/round2/dbstate tuneroot/round2/logs snap
ln -sfn $B/dev/round2/data tuneroot/round2/data
cp $B/round2/code/sys2.py $B/round2/code/hybrid.py snap/
export FV_ROOT=$B/bench/tuneroot COMP_CODE=$B/bench/snap OMP_NUM_THREADS=2 LANCE_LOG=error RUST_LOG=error PYTHONDONTWRITEBYTECODE=1
C="$MONGRELDB_BENCH_ROOT/code/containers.sh"
trap 'bash $C stop; echo TUNE_DONE $(date +%T)' EXIT
bash $C start || { echo CONTAINERS_FAILED; exit 1; }
P=$B/.venv/bin/python
$P comp.py check || exit 1
lane(){ for d in nfcorpusdev fiqadev scifactdev; do echo "== $(date +%T) $1 $d"; timeout 2400 nice -n 15 $P comp.py tune $1 $d || echo FAILED $1 $d; done; }
lane pgvector > t_pg.log 2>&1 &
lane qdrant > t_qd.log 2>&1 &
lane lancedb > t_la.log 2>&1 &
lane sqlitevec > t_sq.log 2>&1 &
wait
