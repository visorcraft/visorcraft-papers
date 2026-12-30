#!/bin/bash
# Consistency rerun on engine 8abf489. MongrelDB rows only. No containers touched.
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
B="$MONGRELDB_BENCH_ROOT/retrieval_stack"
R2=$B/round2
O=$R2/results/consistency_8abf489
L=$R2/logs/consistency_8abf489
mkdir -p $O $L
export FV_ROOT=$B OMP_NUM_THREADS=2 LANCE_LOG=error RUST_LOG=error
P=$B/.venv/bin/python
cd $R2/code
echo "engine $(git -C "${MONGRELDB_REPO:-$MONGRELDB_BENCH_ROOT/src}" rev-parse --short HEAD)"
for s in 1 2 3; do for y in mongreldb_stack mongreldb_stackrr; do echo "== $(date +%T) churn $y $s"; timeout 1800 nice $P churn_fixed.py $y $s 200; done; done
for s in 1 2 3; do for y in mongreldb_stack mongreldb_stack_rls mongreldb_stackrr mongreldb_stackrr_rls mongreldb mongreldb_rls; do echo "== $(date +%T) tt $y $s"; timeout 2400 nice $P timetravel.py $y $s; done; done
echo ROUND2_DONE $(date +%T)
V="$MONGRELDB_BENCH_ROOT/fixes_verify_pass2"
N=$V/results/consistency_8abf489
mkdir -p $N/exp1 $N/asof_sql
cd $V; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=8
for seed in 1 2 3; do for level in none low high; do echo "== $(date +%T) exp1 $seed $level"; timeout 1500 nice -n 10 $V/.venv/bin/python code/exp1.py mongreldb $seed $level --out $N/exp1; done; done
S=$V/scratch/probe_8abf489; mkdir -p $S
pr(){ rm -rf $S/$1; $V/cargo_target/release/$1 $S/$1 > $N/$2 2> $V/logs/consistency_8abf489_$1.err || echo "FAILED $1"; rm -rf $S/$1; }
pr bm25probe bm25_probe.json; pr idprobe identity_probe.json; pr idstored identity_stored_probe.json
for m in plain rls; do rm -rf $S/asof; $V/scratch/t/debug/asof_sql_new $S/asof 60 $m > $N/asof_sql/new_$m.json 2> $V/logs/consistency_8abf489_asof_$m.err || echo "FAILED asof $m"; done; rm -rf $S/asof
echo ALL_DONE $(date +%T)

