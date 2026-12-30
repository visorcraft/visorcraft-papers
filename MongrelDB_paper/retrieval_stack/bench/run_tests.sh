#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
V="$MONGRELDB_BENCH_ROOT/retrieval_stack"; W="${MONGRELDB_REPO:-$MONGRELDB_BENCH_ROOT/src}"
source "$MONGRELDB_BENCH_ROOT/fixes_verify_pass2"/testenv.sh; export CARGO_BUILD_JOBS=14 RUSTC_WRAPPER=; cd $W
echo "== build $(date +%T)"
cargo test --locked --workspace --no-run --message-format=json > $V/bench/artifacts.jsonl 2> $V/logs/test_build.log || { echo TEST_BUILD_FAILED; exit 1; }
echo "== run $(date +%T)"
rm -rf $V/logs/tests
python3 "$MONGRELDB_BENCH_ROOT/fixes_verify_pass2"/run_tests.py $W $V/bench/artifacts.jsonl $V/logs/tests 5 1800
cargo test --locked -p mongreldb-core --test crash_process --test cross_process_lock --no-fail-fast > $V/logs/tests_proc.log 2>&1; echo PROC_EXIT=$?
timeout 1200 cargo test --locked --workspace --doc --no-fail-fast > $V/logs/tests_doc.log 2>&1; echo DOC_EXIT=$?
echo "== ALL_TESTS_DONE $(date +%T)"
