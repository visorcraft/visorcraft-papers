# shellcheck shell=bash
# Sourced by the run scripts. Not meant to be run on its own.
RUNS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$RUNS_DIR/env.sh"
ALL_CKPTS="v8_180 v8base_180 v2_10 v2_20 v2_30 v8anchor_30"
unset PYTHONOPTIMIZE
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
for v in TRAIN_DIR LME_DATA BASE_MODEL RETRIEVER_DIR CKPT_ROOT OUT_ROOT; do
  [[ "${!v}" == /* ]] || { echo "$v must be an absolute path" >&2; exit 1; }
done
mkdir -p "$OUT_ROOT/logs"
export REUSE_MAP="${REUSE_MAP:-$RUNS_DIR/reuse_map.tsv}"

lib() { "$PY" "$RUNS_DIR/runlib.py" "$@"; }
log() { echo "[$(date '+%F %T %Z')] $*"; }
run() {
  log "RUN $(printf '%q ' "$@")"
  local t0=$SECONDS
  "$@"
  log "took $((SECONDS - t0)) s"
}
start_log() {
  LOGFILE="$OUT_ROOT/logs/$1_$(date +%Y%m%d_%H%M%S).log"
  exec > >(tee -i -a "$LOGFILE") 2>&1
  trap 'log "FAILED (status $?). Log: $LOGFILE. Rerun the same command to resume."' ERR
  log "log: $LOGFILE"
}

judge() {  # judge <1|2> <traces> <arm> <outdir>
  local be mo url kv
  if [[ $1 == 1 ]]; then be=$JUDGE_BACKEND; mo=$JUDGE_MODEL; url=$JUDGE_BASE_URL; kv=$JUDGE_API_KEY_ENV
  else be=$JUDGE2_BACKEND; mo=$JUDGE2_MODEL; url=$JUDGE2_BASE_URL; kv=$JUDGE2_API_KEY_ENV; fi
  local extra=()
  if [[ $be == openai ]]; then extra=(--judge-base-url "$url" --judge-api-key-env "$kv"); fi
  local lock_val="$be $mo"
  if [[ ${#extra[@]} -gt 0 ]]; then lock_val="$lock_val ${extra[*]}"; fi
  lib lock "judge$1" "$lock_val"
  run "$PY" -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" \
    --judge-predictions "$2" --judge-backend "$be" --judge-model "$mo" ${extra[@]+"${extra[@]}"} \
    --judge-arms "$3" --judge-baseline-arm "$3" --bf16 --output-dir "$4"
}

lme_arm() {  # lme_arm <ckpt> <T|F|G|Q|L22|A|B> [max_examples] [train_dir] [patched flags...]
  local k=$1 a=$2 n=${3:-0} td=${4:-$TRAIN_DIR}
  shift $(( $# < 4 ? $# : 4 ))
  local d="$OUT_ROOT/lme/$k/$a" arm scope
  if [[ -f $d/DONE ]]; then log "SKIP $k $a (already done)"; return 0; fi
  case $a in
    T) arm=prompt_text_rag; scope=fa_5_11_17_23 ;;
    F|B) arm=mongrel_kv_bf16; scope=full_0_23 ;;
    G) arm=mongrel_kv_bf16; scope=fa_5_11_17_23 ;;
    Q) arm=mongrel_kv_l23q8_restq4; scope=fa_5_11_17_23 ;;
    L22) arm=mongrel_kv_fa_plus_22_bf16; scope=fa_5_11_17_23 ;;
    A) arm=mongrel_kv_bf16; scope=paper_fa_plus_21_22 ;;  # exists only in the patched copy
    *) echo "unknown arm $a"; exit 1 ;;
  esac
  local ad=() v="CKPT_$k"
  if [[ $k != base ]]; then ad=(--adapter-path "${!v}"); fi
  mkdir -p "$d"
  lib mark "$d" "$a" "$(( n > 0 ? n : 500 ))"
  log "=== $k arm $a ==="
  if ! lib gen_done "$d"; then
    run "$PY" -u "$td/eval_longmemeval_s.py" --model "$BASE_MODEL" ${ad[@]+"${ad[@]}"} \
      --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" \
      --arms "$arm" --scope "$scope" --pack-order u_shape --top-k 8 --max-doc-tokens 2048 \
      --max-new-tokens 128 --max-examples "$n" --seed 42 --bf16 "$@" --output-dir "$d/gen"
  fi
  lib drift "$k" "$a"
  judge 1 "$d/gen/longmemeval_s_traces.jsonl" "$arm" "$d/judge"
  lib finish "$k" "$a"
}
