#!/usr/bin/env bash
# Steps 4, 5 and the step 3 point that works without code changes. Sequential and resumable.
# Paths and judge settings: env.sh. Usage: ROOT=/path/to/worker bash run_extended.sh
set -Eeuo pipefail

STEPS="${STEPS:-4 5 3}"            # which steps, in this order
BASE_MODE="${BASE_MODE:-regen}"    # step 5: regen (all four arms) or reuse (needs REUSE_MAP or SAVED_BASE_DIR)
SWEEP_N="${SWEEP_N:-0}"            # step 3: 0 = all 500 questions

source "$(dirname "$0")/common.sh"
start_log extended
lib preflight $ALL_CKPTS

lme_ext="$TRAIN_DIR/eval_external_public_suite.py"
MANIFEST="$OUT_ROOT/locomo/locomo_500.jsonl"
locomo_run() {  # locomo_run <ckpt> <subdir> <arms> <scope>
  local d="$OUT_ROOT/locomo/$1/$2" v="CKPT_$1"
  if [[ -f $d/DONE ]]; then log "SKIP locomo $1 $2"; return 0; fi
  run "$PY" -u "$lme_ext" --eval --benchmark locomo --manifest "$MANIFEST" \
    --model "$BASE_MODEL" --adapter-path "${!v}" --retriever-dir "$RETRIEVER_DIR" \
    --arms "$3" --scope "$4" --pack-order u_shape --top-k 8 --max-doc-tokens 2048 \
    --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$d"
  lib ext_finish "$d" "$1" "$4" "$3"
}

for step in $STEPS; do
  case $step in
  4)
    log "##### Step 4: LoCoMo"
    if [[ ! -f $MANIFEST ]]; then
      [[ -f $LOCOMO_DATA ]] || { echo "Missing $LOCOMO_DATA (see RUNBOOK.md, step 4)"; exit 1; }
      run "$PY" "$lme_ext" --build-manifest --benchmark locomo --input-path "$LOCOMO_DATA" \
        --output-manifest "$MANIFEST" --n-examples 500 --seed 42
    fi
    lib locomo_check "$MANIFEST"
    for k in $ALL_CKPTS; do
      locomo_run "$k" global prompt_text_rag,mongrel_kv_bf16,mongrel_kv_l23q8_restq4 fa_5_11_17_23
      locomo_run "$k" full mongrel_kv_bf16 full_0_23
    done ;;
  5)
    log "##### Step 5: frozen base weights"
    lib lock base_mode "$BASE_MODE"
    if [[ $BASE_MODE == reuse ]]; then lib reuse "${IF_MISSING:-stop}" base
    elif [[ $BASE_MODE != regen ]]; then echo "BASE_MODE must be regen or reuse"; exit 1; fi
    for a in T G Q F; do lme_arm base "$a"; done ;;
  3)
    log "##### Step 3: +layer 22"
    lib lock sweep_n "$SWEEP_N"
    for k in $ALL_CKPTS; do lme_arm "$k" L22 "$SWEEP_N"; done ;;
  *) echo "unknown step $step"; exit 1 ;;
  esac
done

"$PY" "$RUNS_DIR/collect_results.py" --out-root "$OUT_ROOT" > "$OUT_ROOT/RESULTS.md"
log "done. Send back $OUT_ROOT/RESULTS.md and $OUT_ROOT/results.json"
