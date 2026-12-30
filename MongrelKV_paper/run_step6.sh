#!/usr/bin/env bash
# Step 6: regrade saved T, F, G, Q, and FQ arms with the second judge (default: microsoft/phi-4).
# No new generation. Needs each requested arm present under $OUT_ROOT/lme/<ckpt>/<arm>/DONE.
# Usage:
#   bash run_step6.sh                              # all 6 checkpoints x (T F G Q FQ)
#   CKPTS="v8_180" ARMS="T" COLLECT=0 bash run_step6.sh   # single-arm check
set -Eeuo pipefail
source "$(dirname "$0")/common.sh"
CKPTS="${CKPTS:-$ALL_CKPTS}"
ARMS="${ARMS:-T F G Q FQ}"
COLLECT="${COLLECT:-1}"
start_log step6

arm_eval_name() {
  case $1 in
    T) echo prompt_text_rag ;;
    F|G) echo mongrel_kv_bf16 ;;
    Q|FQ) echo mongrel_kv_l23q8_restq4 ;;
    *) echo "unknown step 6 arm: $1" >&2; exit 1 ;;
  esac
}

for k in $CKPTS; do for a in $ARMS; do
  [[ -f $OUT_ROOT/lme/$k/$a/DONE ]] || { echo "Missing $OUT_ROOT/lme/$k/$a. Run run_mvp.sh / run_quant_full.sh first."; exit 1; }
done; done

for k in $CKPTS; do for a in $ARMS; do
  d="$OUT_ROOT/judge2/$k/$a"
  if [[ -f $d/DONE ]]; then log "SKIP judge2 $k $a"; continue; fi
  arm="$(arm_eval_name "$a")"
  judge 2 "$OUT_ROOT/lme/$k/$a/gen/longmemeval_s_traces.jsonl" "$arm" "$d/judge"
  lib finish "$k" "$a" "$d/judge"
done; done

if [[ $COLLECT == 1 ]]; then
  "$PY" "$RUNS_DIR/patches/matched_abstention.py" --out-root "$OUT_ROOT" > /dev/null
  "$PY" "$RUNS_DIR/collect_results.py" --out-root "$OUT_ROOT" > "$OUT_ROOT/RESULTS.md"
  "$PY" "$RUNS_DIR/collect_phi4_full.py" --out-root "$OUT_ROOT" > "$OUT_ROOT/RESULTS_phi4_full.md"
  log "done. Send back $OUT_ROOT/RESULTS.md, $OUT_ROOT/results.json, $OUT_ROOT/RESULTS_phi4_full.md, and $OUT_ROOT/results_phi4_full.json"
fi
