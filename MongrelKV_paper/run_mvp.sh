#!/usr/bin/env bash
# Steps 1 and 2 (minimum viable paper). Sequential and resumable.
# Paths and judge settings: env.sh (CKPT_ROOT, DATA_ROOT, OUT_ROOT, JUDGE_*).
# Usage: ROOT=/path/to/worker bash run_mvp.sh [--plan|--smoke]
set -Eeuo pipefail

# reuse = 11 new arms if all 13 saved arms are found; regen = all 24 arms anew.
MODE="${MODE:-reuse}"
# What to do when a saved arm is missing: stop (default) or regen.
IF_MISSING="${IF_MISSING:-stop}"

source "$(dirname "$0")/common.sh"
start_log mvp
case $MODE in reuse|regen) ;; *) echo "MODE must be reuse or regen"; exit 1 ;; esac
lib preflight $ALL_CKPTS

if [[ "${1:-}" == --smoke ]]; then
  # Two questions each for G and F on the first checkpoint. Checks the setup; results are not used.
  for spec in "G fa_5_11_17_23" "F full_0_23"; do
    set -- $spec
    run "$PY" -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" \
      --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope "$2" \
      --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 2 \
      --seed 42 --bf16 --output-dir "$OUT_ROOT/smoke/$1/gen"
    judge 1 "$OUT_ROOT/smoke/$1/gen/longmemeval_s_traces.jsonl" mongrel_kv_bf16 "$OUT_ROOT/smoke/$1/judge"
  done
  log "smoke test passed"; exit 0
fi

if [[ "${1:-}" != --plan || -f $OUT_ROOT/.lock_mode ]]; then lib lock mode "$MODE"; fi
lib planmode "$MODE"
if [[ $MODE == reuse ]]; then lib reuse "$IF_MISSING" $ALL_CKPTS; fi
todo=0
for k in $ALL_CKPTS; do for a in G T Q F; do
  [[ -f $OUT_ROOT/lme/$k/$a/DONE ]] || { todo=$((todo+1)); log "to run: $k $a"; }
done; done
log "$todo arms left, about $((todo*14)) minutes at 14 min per arm (estimate)"
if [[ "${1:-}" == --plan ]]; then exit 0; fi

log "##### Step 1: arms T, G, Q (completed or reused arms are skipped)"
for k in $ALL_CKPTS; do
  lme_arm "$k" G
  lme_arm "$k" T
  lme_arm "$k" Q
done

log "##### Step 2: arm F"
lme_arm v8_180 F
lme_arm v8base_180 F
lme_arm v2_10 F
lme_arm v2_20 F
lme_arm v2_30 F
lme_arm v8anchor_30 F

log "collecting results"
"$PY" "$RUNS_DIR/collect_results.py" --out-root "$OUT_ROOT" > "$OUT_ROOT/RESULTS.md"
log "done. Send back $OUT_ROOT/RESULTS.md and $OUT_ROOT/results.json"
