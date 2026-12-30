#!/bin/bash
MONGRELDB_BENCH_ROOT="${MONGRELDB_BENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
B="$MONGRELDB_BENCH_ROOT/retrieval_stack"; cd "$B/round2"
export FV_ROOT=$B OMP_NUM_THREADS=2 LANCE_LOG=error RUST_LOG=error PYTHONDONTWRITEBYTECODE=1
P=$B/.venv/bin/python; C="$MONGRELDB_BENCH_ROOT/code/containers.sh"
(cd $B && sha256sum -c results/frozen_config.sha256) || { echo SHA_FAILED; exit 1; }
trap 'bash $C stop; echo BENCH_END $(date +%T)' EXIT
bash $C start || { echo CONTAINERS_FAILED; exit 1; }
run(){ echo "== $(date +%T) $*"; timeout 1500 nice $P "$@" 2>>logs/hybrid.err || echo "FAILED $*"; }
best(){ $P -c "import json;print(json.load(open('$B/results/competitor_selection.json'))['selected']['$1'])"; }
for d in fiqa scifact; do
  for y in mongreldb_bm25 mongreldb_rrf1 mongreldb_lex mongreldb_stack mongreldb_stackrr pgvector lancedb qdrant sqlitevec pgvector_rrf1 lancedb_rrf1 qdrant_rrf1 sqlitevec_rrf1; do run code/hybrid.py $y $d 0 full; done
  for e in pgvector lancedb qdrant sqlitevec; do run $B/bench/comp.py run $e $(best $e) $d 0 full; done
done
for s in 1 2 3; do
  for y in mongreldb_rrf1 mongreldb_stack mongreldb_stackrr pgvector_rrf1 lancedb_rrf1 qdrant_rrf1 sqlitevec_partrrf1; do run code/hybrid.py $y fiqa $s scoped; done
  for e in pgvector lancedb qdrant sqlitevec; do run $B/bench/comp.py run $e $(best $e) fiqa $s scoped; done
done
