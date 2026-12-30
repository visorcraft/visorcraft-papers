#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
V="$MONGRELDB_BENCH_ROOT/fixes_verify_pass2"; W="${MONGRELDB_REPO:-$MONGRELDB_BENCH_ROOT/src}"
source $V/testenv.sh; export CARGO_BUILD_JOBS=14; cd $W
echo "== build $(date +%T)"
cargo test --locked --workspace --no-run --message-format=json > $V/scratch/artifacts.jsonl 2> $V/logs/test_build.log || { echo TEST_BUILD_FAILED; exit 1; }
echo "== run $(date +%T)"
rm -rf $V/logs/tests
python3 $V/run_tests.py $W $V/scratch/artifacts.jsonl $V/logs/tests 5 1800
cargo test --locked -p mongreldb-core --test crash_process --test cross_process_lock --no-fail-fast > $V/logs/tests_proc.log 2>&1; echo PROC_EXIT=$?
timeout 1200 cargo test --locked --workspace --doc --no-fail-fast > $V/logs/tests_doc.log 2>&1; echo DOC_EXIT=$?
echo "== ALL_TESTS_DONE $(date +%T)"
