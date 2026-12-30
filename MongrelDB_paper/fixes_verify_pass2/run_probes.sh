#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
V="$MONGRELDB_BENCH_ROOT/fixes_verify_pass2"; S="$V/scratch/probe"; mkdir -p "$S"
pr(){ rm -rf $S/$1; $V/cargo_target/release/$1 $S/$1 > $V/results/$2 2> $V/logs/$1.err || echo "FAILED $1"; rm -rf $S/$1; }
pr bm25probe bm25_probe.json; pr idprobe identity_probe.json; pr idstored identity_stored_probe.json
for m in plain rls; do rm -rf $S/asof; $V/scratch/t/debug/asof_sql_new $S/asof 60 $m > $V/results/asof_sql/new_$m.json 2> $V/logs/asof_$m.err || echo "FAILED asof $m"; done; rm -rf $S/asof
$V/.venv/bin/python $V/summ_asof.py
echo PROBES_DONE
