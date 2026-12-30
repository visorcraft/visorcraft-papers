#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
V="$MONGRELDB_BENCH_ROOT/fixes_verify_pass2"
bash $V/run_build.sh > $V/logs/build.log 2>&1 || { echo BUILD_FAILED; exit 1; }
bash $V/run_probes.sh > $V/logs/probes.log 2>&1
bash $V/run_tests.sh > $V/logs/run_tests.log 2>&1
echo TESTS_PHASE_DONE
