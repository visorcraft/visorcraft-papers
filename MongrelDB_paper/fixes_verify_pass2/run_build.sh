#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
V="$MONGRELDB_BENCH_ROOT/fixes_verify_pass2"
export CARGO_BUILD_JOBS=14 CXX=g++ CARGO_TERM_COLOR=never
(cd $V/round2/code/adapter && CARGO_TARGET_DIR=$V/cargo_target cargo build --release) || { echo BUILD_FAILED r2; exit 1; }
(cd $V/code/mdb_adapter && CARGO_TARGET_DIR=$V/cargo_target cargo build --release) || { echo BUILD_FAILED r1; exit 1; }
(cd $V/asof_sql/new && CARGO_TARGET_DIR=$V/scratch/t CARGO_PROFILE_DEV_OPT_LEVEL=2 CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 cargo build) || { echo BUILD_FAILED asof; exit 1; }
echo BUILD_DONE
