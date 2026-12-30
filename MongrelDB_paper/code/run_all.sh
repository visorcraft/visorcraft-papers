#!/bin/bash
set -e
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$MONGRELDB_BENCH_ROOT"
mkdir -p src data/raw models results/raw logs dbstate
COMMIT=f448035d0d9f0b04ff11b2bc7aab14fd6afc4186   # v0.70.4
if [ ! -f src/COMMIT ]; then git -C "${MONGRELDB_REPO:?Set MONGRELDB_REPO to a local checkout of visorcraft/mongreldb}" archive $COMMIT | tar -x -C src; echo $COMMIT > src/COMMIT; fi
[ -d .venv ] || bash code/setup_env.sh
[ -f code/mdb_adapter/Cargo.lock ] || cp src/Cargo.lock code/mdb_adapter/
(cd code/mdb_adapter && CARGO_TARGET_DIR=$PWD/../../cargo_target cargo build --release -j 8)
[ -f data/raw/hotpot_val.parquet ] || curl -fSL -o data/raw/hotpot_val.parquet https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet
[ -f models/Qwen3-4B-Instruct-2507-Q6_K.gguf ] || hf download unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q6_K.gguf --local-dir models
[ -f data/exp1_meta.json ] || .venv/bin/python code/prep_exp1.py
[ -f data/exp2.json ] || .venv/bin/python code/prep_exp2.py
bash code/containers.sh start
bash code/capture_env.sh
.venv/bin/python code/test_judge.py
bash code/run_exp1.sh
[ -f results/exp1b_transfer.json ] || .venv/bin/python code/exp1b_transfer.py
bash code/llm_server.sh > logs/llm_rerun.log 2>&1 & LLM=$!
until curl -sf localhost:58081/health >/dev/null; do sleep 2; done
bash code/run_exp2.sh
.venv/bin/python code/summarize.py
.venv/bin/python code/anomalies.py
.venv/bin/python code/exp2_extra.py
kill $LLM
bash code/containers.sh stop
