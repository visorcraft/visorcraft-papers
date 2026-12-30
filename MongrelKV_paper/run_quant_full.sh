#!/usr/bin/env bash
# Quantized complete-state arms. Sequential and resumable.
# Usage: bash run_quant_full.sh smoke         # 6 questions, FQ
#        bash run_quant_full.sh               # FQ on six checkpoints
#        bash run_quant_full.sh int8-smoke    # optional (requires unshipped patches/uniform_int8.patch; not used in paper tables)
#        bash run_quant_full.sh int8          # optional F8 on six checkpoints
set -Eeuo pipefail
WHAT="${1:-fq}"
CKPTS="${CKPTS:-v8_180 v8base_180 v2_10 v2_20 v2_30 v8anchor_30}"
source "$(dirname "$0")/common.sh"
start_log "quant_full_$WHAT"
ARM=mongrel_kv_l23q8_restq4
PT="$OUT_ROOT/patched_int8"

"$PY" -c "import sys; sys.path.insert(0, '$RUNS_DIR'); import collect_results as c; assert 'FQ' in c.ARMS" \
  || { echo "collect_results.py is not updated. See NEXT_RUNS.md section 6."; exit 1; }

gen() {  # gen <ckpt> <train_dir> <n> <outdir> [flags]
  local v="CKPT_$1" td=$2 n=$3 out=$4; shift 4
  run "$PY" -u "$td/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "${!v}" \
    --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" \
    --arms "$ARM" --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 \
    --max-new-tokens 128 --max-examples "$n" --seed 42 --bf16 "$@" --output-dir "$out"
}

apply_int8() {
  if [[ -f $PT/APPLIED ]]; then return 0; fi
  echo "82f171b40a2f7c4dbeb888df93fac0a77c2929cc1677d024db83ac6773307e79  $TRAIN_DIR/eval_longmemeval_s.py" | sha256sum --check -
  rm -rf "$PT"; mkdir -p "$PT"
  cp -rL "$TRAIN_DIR" "$PT/train"
  (cd "$PT" && GIT_CEILING_DIRECTORIES="$OUT_ROOT" git apply "$RUNS_DIR/patches/uniform_int8.patch")
  "$PY" "$PT/train/eval_longmemeval_s.py" --help > "$PT/help.txt"
  grep -q -- --paper-uniform-int8 "$PT/help.txt"
  touch "$PT/APPLIED"
}

smoke() {  # smoke <FQ|F8> <train_dir> [flags]
  local a=$1 td=$2 d="$OUT_ROOT/smoke_quant/$1"; shift 2
  gen v8_180 "$td" 6 "$d/gen" "$@"
  judge 1 "$d/gen/longmemeval_s_traces.jsonl" "$ARM" "$d/judge"
  "$PY" - "$RUNS_DIR" "$OUT_ROOT" "$a" <<'EOF'
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import collect_results as cr
root, a = Path(sys.argv[2]), sys.argv[3]
d = root / "smoke_quant" / a
L = cr.load_arm(d, arm="mongrel_kv_l23q8_restq4")
errs = cr.config_errors(L["rep"], "v8_180", a, 6)
if L["rep"].get("startup_equiv_passed") is not True: errs.append("startup gate not passed")
q = (L["rep"].get("startup_equiv_report") or {}).get("quant_diagnostic") or {}
if len(q.get("scope_layers") or []) != 24: errs.append("quant diagnostic does not cover 24 layers")
if q.get("quant_startup_finite") is not True: errs.append("quant diagnostic not finite")
m = cr.metrics(L["rows"])
if m["n"] != 6 or m["invalid"]: errs.append(f"n={m['n']} invalid={m['invalid']}")
f = root / "lme/v8_180/F"
if (f / "DONE").is_file():
    F = cr.load_arm(f)["rows"]
    if any(F[k]["pack"] != r["pack"] for k, r in L["rows"].items()): errs.append("packed evidence differs from F")
    print("answers differing from F:", sum(F[k]["pred"] != r["pred"] for k, r in L["rows"].items()), "of 6")
print("quant vs full cosine:", q.get("long_quant_vs_full_cosine"), "| correct:", m["correct"], "of 6")
if errs: sys.exit("SMOKE FAILED: " + "; ".join(errs))
(d / "OK").touch()
print("SMOKE OK")
EOF
}

full() {  # full <FQ|F8> <train_dir> [flags]
  local a=$1 td=$2 k d; shift 2
  [[ -f $OUT_ROOT/smoke_quant/$a/OK ]] || { echo "Run the smoke test for $a first"; exit 1; }
  for k in $CKPTS; do
    d="$OUT_ROOT/lme/$k/$a"
    if [[ -f $d/DONE ]]; then log "SKIP $k $a"; continue; fi
    mkdir -p "$d"
    lib mark "$d" "$a" 500
    log "=== $k arm $a ==="
    if ! lib gen_done "$d"; then gen "$k" "$td" 0 "$d/gen" "$@"; fi
    lib drift "$k" "$a"
    judge 1 "$d/gen/longmemeval_s_traces.jsonl" "$ARM" "$d/judge"
    lib finish "$k" "$a"
  done
  "$PY" "$RUNS_DIR/collect_results.py" --out-root "$OUT_ROOT" > "$OUT_ROOT/RESULTS_quant.md"
  log "done. Send back $OUT_ROOT/RESULTS_quant.md and $OUT_ROOT/results.json"
}

case $WHAT in
  smoke) lib preflight v8_180; smoke FQ "$TRAIN_DIR" ;;
  fq) lib preflight $CKPTS; full FQ "$TRAIN_DIR" ;;
  int8-smoke) lib preflight v8_180; apply_int8; smoke F8 "$PT/train" --paper-uniform-int8 ;;
  int8) lib preflight $CKPTS; full F8 "$PT/train" --paper-uniform-int8 ;;
  *) echo "usage: run_quant_full.sh [smoke|fq|int8-smoke|int8]"; exit 1 ;;
esac
