#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
V="$MONGRELDB_BENCH_ROOT/fixes_verify_pass2"; cd "$V"; P="$V/.venv/bin/python"
bash "$MONGRELDB_BENCH_ROOT/code/containers.sh" start || { echo CONTAINERS_FAILED; bash "$MONGRELDB_BENCH_ROOT/code/containers.sh" stop; exit 1; }
trap 'bash "$MONGRELDB_BENCH_ROOT/code/containers.sh" stop' EXIT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=8 LANCE_CPU_THREADS=8
run(){ echo "== $(date +%T) $*"; timeout 1500 nice -n 10 $P "$@" || echo "FAILED $*"; }
$P code/test_judge.py
for seed in 1 2 3; do for level in none low high; do for s in mongreldb pgvector lancedb qdrant sqlitevec; do run code/exp1.py $s $seed $level; done; done; done
for level in none high; do run code/exp1.py mongreldb 1 $level --mode auth; done
run code/exp1b_transfer.py
$P code/summarize.py > logs/summ1.log 2>&1 || echo FAILED summ1
$P code/anomalies.py > logs/anom.log 2>&1 || echo FAILED anom
echo EXP1_DONE
unset OPENBLAS_NUM_THREADS RAYON_NUM_THREADS LANCE_CPU_THREADS
cd round2; export OMP_NUM_THREADS=2 LANCE_LOG=error RUST_LOG=error
run(){ echo "== $(date +%T) $*"; timeout 1500 nice $P "$@" || echo "FAILED $*"; }
for d in scifact fiqa; do run code/hybrid.py mongreldb_bm25 $d 0 full; done
for s in 1 2 3; do for y in mongreldb_bm25 pgvector lancedb qdrant sqlitevec_part; do run code/hybrid.py $y fiqa $s scoped 2>>logs/hybrid.err; done; done
for s in 0 1 2; do run code/identity.py mongreldb $s; done
for s in 1 2 3; do
 run code/churn.py mongreldb $s 20
 run code/timetravel.py mongreldb $s; run code/timetravel.py mongreldb_rls $s
 for y in pgvector lancedb qdrant sqlitevec; do run code/timetravel.py $y $s 2>>logs/tt.err; done
 run code/underfill.py mongreldb $s
 run code/enc.py plain $s; run code/enc.py enc $s
 for y in mongreldb pgvector lancedb qdrant sqlitevec; do run code/churn_fixed.py $y $s 200 2>>logs/cf.err; done
done
$P code/summarize.py > logs/summ2.log 2>&1 || echo FAILED summ2
echo BENCH_DONE $(date +%T)
