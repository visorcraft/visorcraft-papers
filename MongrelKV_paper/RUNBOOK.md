# MongrelKV paper: evaluation run sheet

Everything here is evaluation of existing checkpoints. No training.

## Quick start (minimum viable paper)

```bash
unzip runs.zip && cd runs          # run from this folder on the GPU worker
export ROOT=/path/to/workspace   # REPLACE with your worker root
source ./env.sh                        # edit paths here if your layout differs

bash run_mvp.sh --plan     # checks files and hashes, finds saved outputs, lists what will run. No GPU work.
bash run_mvp.sh --smoke    # optional: two questions each for G and F
nohup bash run_mvp.sh > mvp.out 2>&1 &
```

Then send back `$OUT_ROOT/RESULTS.md` and `$OUT_ROOT/results.json`.

If `--plan` stops because saved outputs are missing, either list them in `reuse_map.tsv` (copy `reuse_map.example.tsv`), add `IF_MISSING=regen` to generate just the missing ones, or use `MODE=regen` to generate all 24 arms. Rerunning the same command resumes. Finished arms are skipped, and the evaluator resumes a half-finished generation file on its own. A half-finished judging pass restarts, because the judge writes only at the end.

## Overview

| Priority | Step | Script | New arm runs | Estimated time |
|---|---|---|---|---|
| Must have | 1. Arm G on five checkpoints | `run_mvp.sh` | 5 | 70 min |
| Must have | 2. Arm F on six checkpoints | `run_mvp.sh` | 6 | 84 min |
| Next | 4. LoCoMo, four arms | `run_extended.sh` | 24 | 8.0 h |
| Next | 5. Frozen base, four arms | `run_extended.sh` | 4 | 56 min |
| Later | 3. +layer 22 | `run_extended.sh` | 6 | 84 min |
| Later | 3. Subset A and Tail B (patched, untested) | `patches/run_step3_patched.sh` | 12 | 2.8 h |
| Later | 6. Statistics and second judge | `run_step6.sh` | 0 (12 judging passes) | under 2.8 h |

Totals with the defaults: MVP 11 arms, about 2.6 h (24 arms and 5.6 h with `MODE=regen`). Extended 34 arms, about 10.3 h. Everything 57 arms, about 15.7 h, plus the second-judge passes.

Time sources, all estimates:
- LongMemEval-S: 14 min per 500-question arm including judging, from `champion_base_r16_kvfirst80.md` in mindfall (repeated in two other `champion_*.md` files). The note names no GPU. F and Tail B run attention through 20 extra layers and may be slower. Each arm here is its own process, so model loading and retrieval repeat per arm.
- LoCoMo: 3,605 s for three arms on base Bolt, `docs/benchmarks.md` line 836. Those arms were RAG, mixed KV and mem_off, and untuned answers are long, so treat this as rough.
- Second judge: no separate judging time is recorded. 2.8 h is the ceiling from 12 x 14 min, which includes generation.
- The scripts log the real duration of each command. Correct the estimates after the first arm.

Code reviewed on `mindfall` `v1.0.0` (`4688280`, clean anonymized `eval_longmemeval_s.py` SHA `82f171b40a2f7c4d`), `mindfall-experiments`, `MongrelKV` `v1.0.0` (`3205565`), and `TriPi` `v3.0.0` (`8b952bf`). MongrelKV and TriPi hold no evaluator commands for these runs. All scores come from the Python evaluators in `mindfall/train`, so no MongrelKV build is needed.

## Decisions to confirm before starting

These are proposals. None comes from the repos. Changing a sweep choice after a partial run requires a new `OUT_ROOT`.

| Decision | Proposed default | Why |
|---|---|---|
| Reuse or regenerate (steps 1, 2) | Reuse the 13 saved T, G and Q arms | 11 runs instead of 24, and the published numbers stay as they are. Choose `MODE=regen` if the GPU or software stack differs from the original. |
| Quantization equivalence margin (Q-G) | 3 points; equivalent only if the 90% CI lies inside +/-3 | 2 points is likely too strict: with 10-15% discordant pairs the 90% half-width is about 2.3-2.8 points. To change: `--quant-margin`. |
| Largest acceptable abs(F-T) | 2 points (10 questions) | A path effect that size would already be half of the smallest total gap. To change: `--path-margin`. |
| F=T text | Exact match of `pred` (after citation stripping) | This is what the judge sees. The raw-output match is printed too. |
| Step 3, +layer 22 | Global layers + 22 | Built in. Layer 22 also feeds the 15 shared consumers. |
| Step 3, Subset A | Global layers + 21 and 22 | The two-layer point, nested inside the existing `fa_plus_top17` scope. |
| Step 3, Tail B | All 20 local layers, last 128 prefix tokens | A quarter of the 512 window. It roughly equals the top-ranked chunk, which sits last. |
| Step 3 sample | All 500 questions | The repo's parity rule asks for 500/500. `SWEEP_N=200` cuts cost but samples types round-robin, which reweights them. |
| Step 3 summary effect | L22 minus G with 95% CI | The point available today. Recovery shares (X-G)/(F-G) are printed as well. |
| Held-out benchmark | LoCoMo, 500 questions, seed 42 | The paper's preferred choice. |
| LoCoMo primary metric | Token F1 (`ans_f1`) on the 388 answerable questions | Matches the historical LoCoMo reporting. Switch to `contains_gold` if you expect answer length to drive F1 (`--locomo-metric`). Companions: containment, EM, answer length, false abstention, abstention recall. |
| Step 5 | Regenerate all four arms | The ledger entry for the frozen base is on revision `b33a3fe`, and its output path is not recorded. |
| Statistics | 10,000 resamples, seed 42; stratified by question type; LoCoMo clustered by conversation | Same algorithm as the evaluator. |
| Second judge | `microsoft/phi-4`, local hf | Different family from Qwen and Gemma, similar size, not gated, loads as a CausalLM. Alternative: `mistralai/Mistral-Small-24B-Instruct-2501` (about 47 GB of weights). |
| Matched-abstention cell | Q-T on answerable questions neither arm refused | Bounds at equal abstention are reported beside it. |

To apply a changed margin or metric afterward, rerun `collect_results.py` with the matching flag.

## 1. Prerequisites

### GPU and VRAM
- One CUDA GPU with BF16. The checkpoints were trained on `blackwell-npg4-uk6`, `blackwell-pg4-uk1`, `blackwell-pg4-uk4` and `blackwell-npg4-uk7` (`ledger/bolt/runs.jsonl`). Other recipes call these G4 hosts 96 GB.
- Minimum: about 40 GB, or 48 GB and up for comfort. This is my estimate, since the repos give no measured peak. Qwen2.5-14B has 14.8B parameters, about 30 GB in BF16. Bolt has 8.0B, about 16 GB. They run one after the other.
- Without CUDA the evaluator silently runs on CPU in FP32, so preflight refuses that.
- The custom retriever may download `BAAI/bge-base-en-v1.5` from the Hub. Keep the HF cache from the original worker or allow Hub access.

### Environment
mindfall has no `requirements.txt`, `pyproject.toml` or install command for its Python code. The recipes only say to activate the Mindfall CUDA BF16 environment with PEFT and Gemma 4 support. **Use the same environment that produced the original evaluations.**

Only on a fresh machine (UNCONFIRMED: packages are taken from imports; peft and transformers versions are not pinned anywhere):

```bash
python3 -m venv "$HOME/mindfall-env" && source "$HOME/mindfall-env/bin/activate"
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.27.1 peft accelerate safetensors numpy huggingface_hub
```

`torch 2.11.0+cu128` is the build `docs/gate_optimization_guide.md` recommends for Blackwell sm_120. `transformers 5.27.1` is a version mentioned in the mindfall docs. `accelerate` is needed by the judge's `device_map="auto"`. `uv pip install` accepts the same arguments. If you build a fresh environment, prefer `MODE=regen`.

Check, on the worker:

```bash
python -c "import torch, transformers, peft, accelerate; import transformers.models.gemma4.modeling_gemma4; print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.get_device_name(0))"
sha256sum "$TRAIN_DIR/eval_longmemeval_s.py"    # expect 82f171b40a2f7c4d... (and file hashes below)
hf download Qwen/Qwen2.5-14B-Instruct     # only if not already cached
```

Preflight checks these files in `$TRAIN_DIR` and stops on a difference. `ALLOW_DRIFT=1` overrides this, the base fingerprint and the environment-consistency check; use it only knowingly.

| File | SHA-256 prefix |
|---|---|
| `eval_longmemeval_s.py` | `82f171b40a2f7c4d` |
| `eval_external_public_suite.py` | `151d81e75c473e37` |
| `approach2_p57_dual_channel.py` | `823c4f14bd2edc30` |
| `approach2_p58_mongrel_kv.py` | `320d2ce30be31f6e` |
| `memory_protocol.py` | `61d8b09eb6d4dfd4` |

### Required files

| Variable | Default | Must contain |
|---|---|---|
| `TRAIN_DIR` | `$ROOT/mindfall/train` | The whole `train/` folder from `https://github.com/visorcraft/mindfall` (`v1.0.0` / `4688280`, verified by `eval_longmemeval_s.py` SHA `82f171b40a2f7c4d`) |
| `BASE_MODEL` | `$ROOT/models/bolt_e4b_bf16` | Original unrotated `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`: `config.json`, tokenizer, safetensors. V/O fingerprint `48014588a71e62d2` |
| `LME_DATA` | `$ROOT/data/longmemeval_s_cleaned.json` | SHA-256 `d6f21ea9d60a0d56...` |
| `RETRIEVER_DIR` | `$ROOT/ckpts/p2_retriever` | Fingerprint `a483def1e943f032...`, required because an empty retriever falls back to BM25 only |
| `OUT_ROOT` | `$ROOT/paper_runs` | Created by the scripts. Keep the same absolute paths between sessions. |
| `LOCOMO_DATA` | `$ROOT/data/locomo10.json` | Step 4 only |
| `JUDGE_MODEL` | `Qwen/Qwen2.5-14B-Instruct` | Local hf, no endpoint. `JUDGE_BASE_URL` applies only with `JUDGE_BACKEND=openai`. |

If missing:

```bash
hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 --local-dir "$BASE_MODEL"
hf download xiaowu0162/longmemeval-cleaned longmemeval_s_cleaned.json --repo-type dataset --local-dir "$DATA_ROOT"
```

Download the 13 LoRA adapters and the P2 dense retriever (`mindfall_p2_retriever`, `RETRIEVER_DIR=$ROOT/adapters/mindfall_p2_retriever`) via `./download_adapters.sh "$ROOT/adapters"` (GitHub Release `paper-artifacts-v1`), and clone `https://github.com/visorcraft/mindfall` (`v1.0.0` / `4688280`, verified by `eval_longmemeval_s.py` SHA `82f171b40a2f7c4d`) for `$TRAIN_DIR`.

Each checkpoint folder needs `adapter_model.safetensors` and `adapter_config.json`. Keep `mindfall_base_fingerprint.json` and the tokenizer if present.

| Paper name | Key in outputs | Folder under `$CKPT_ROOT` | Weights SHA-256 prefix | Existing T / Q (of 500) |
|---|---|---|---|---|
| v8/180 | `v8_180` | `stage1_r32_text_teacher_v44bal7_v8/checkpoint-180` | `30300c07222f3e68` | 281 / 236 |
| v8base/180 | `v8base_180` | `stage1_r32_text_teacher_v44bal7_v8base/checkpoint-180` | `bb458b19da6b2211` | 259 / 231 |
| v8base_180_v2/10 | `v2_10` | `s2_v8base_180_v2/checkpoint-10` | `f7b2d938e73f1bf2` | 267 / 236 |
| v8base_180_v2/20 | `v2_20` | `s2_v8base_180_v2/checkpoint-20` | `fe6ff6af1842af94` | 268 / 236 |
| v8base_180_v2/30 | `v2_30` | `s2_v8base_180_v2/adapter_final` | `0d6fdcdac35b1b08` | 266 / 239, G 232 |
| v8anchor/30 | `v8anchor_30` | `stage1_r32_text_teacher_v44bal7_v8base135_to_v8anchor/checkpoint-30` | `1c8edaced92e1f60` | 264 / 240 |

Override any single folder with `export CKPT_<key>=/path`. Arms are G = global-only BF16, Q = global-only mixed INT8/INT4, F = all 24 layers BF16, T = text.

## 2. How the existing runs were launched, and reuse

- **T (recorded).** All four recipes have identical `predict` and `judge` commands: `--arms prompt_text_rag --scope fa_5_11_17_23` with the same settings used below, output in `$ROOT/runs/<run>/eval/<checkpoint>/lme` and `.../judge`. Recipes pin mindfall `b28ab80` or `260f1e2`; ledger entries say `260f1e2`.
- **Q and G (not recorded).** The ledger stores scores and arm names `mongrel_kv_l23q8_restq4` and `mongrel_kv_bf16`, but no command, scope or output path. The sibling stage-2 recipes (for example `s2_v8_180_v2.json`) run `mongrel_kv_l23q8_restq4` with `--scope fa_5_11_17_23` and otherwise identical settings.
- **Frozen base.** `eval_frozen_base_text_rag.json` records `--arms prompt_text_rag,mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23` without an adapter, but leaves `$E` undefined. Its HotpotQA command uses flags the current evaluator lacks; this run sheet does not use it.

Reused by default: T and Q for all six checkpoints, and G for v8base_180_v2/30. Nothing else is reused.

The script searches `$SAVED_ROOT/<run>/` and accepts a saved arm only if its `run_config` matches the adapter hash, scope, data, retriever and all settings, all 500 verdicts are valid and belong to those generations, and the number correct equals the ledger. It copies accepted files and never edits originals. After each new generation it compares `packed_d_ids_sha256` with the other arms of that checkpoint and stops on drift before judging.

To find stray outputs: `find /your/backup -name longmemeval_s_report.json`. If the `<run>` folders sit in another root, set `SAVED_ROOT`.

## Output layout for every LongMemEval-S arm

| What | Where |
|---|---|
| Generations | `$OUT_ROOT/lme/<key>/<arm>/gen/longmemeval_s_traces.jsonl` |
| Config and startup gate | `.../gen/longmemeval_s_report.json` (`startup_equiv_passed`, `startup_equiv_report`) |
| Verdicts | `.../judge/longmemeval_judge_traces.jsonl` |
| Metrics | `.../judge/longmemeval_judge_report.json` under `arms.<evaluator arm>` |
| Provenance | `.../source.json`, `.../DONE` |
| Logs | `$OUT_ROOT/logs/` |

Arm folder names: `T`, `F`, `G`, `Q`, `L22`, `A`, `B`. Each arm is judged alone, so confidence intervals come from `collect_results.py`, which reimplements the evaluator's paired bootstrap and McNemar test. The commands below are the expanded form of what the scripts run. Run the scripts rather than pasting these by hand, since only the scripts validate and mark outputs done.

Never add `--skip-startup-equiv-gate`. If the gate fails, stop and look into it. The script also stops on any invalid verdict (`ALLOW_INVALID=1` accepts them).

## Step 1 (must have): arm G

- Runs: 5 (G on v8base_180_v2/30 is reused). Estimate: 70 min (14 min each, `champion_base_r16_kvfirst80.md`).
- Fills: tab:p1 G; tab:p2 G-T and Q-G.
- Read: `arms.mongrel_kv_bf16.judge_accuracy_overall` in `$OUT_ROOT/lme/<key>/G/judge/longmemeval_judge_report.json`.

```bash
# v8/180, arm G -> tab:p1 column G, tab:p2 G-T and Q-G
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/G/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8_180/G/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/G/judge"

# v8base/180, arm G -> tab:p1 column G, tab:p2 G-T and Q-G
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8base_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/G/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8base_180/G/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/G/judge"

# v8base_180_v2/10, arm G -> tab:p1 column G, tab:p2 G-T and Q-G
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_10" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/G/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_10/G/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/G/judge"

# v8base_180_v2/20, arm G -> tab:p1 column G, tab:p2 G-T and Q-G
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_20" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/G/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_20/G/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/G/judge"

# v8anchor/30, arm G -> tab:p1 column G, tab:p2 G-T and Q-G
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8anchor_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/G/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8anchor_30/G/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/G/judge"
```

With `MODE=regen`, the 13 arms in `commands_regen_only.sh` run too.

## Step 2 (must have): arm F

- Runs: 6. Estimate: 84 min (same source).
- Fills: tab:p1 F and F=T text; tab:p2 F-T and G-F.
- Read: `arms.mongrel_kv_bf16.judge_accuracy_overall`. F uses the same arm name as G, so the scope is the only difference and F needs its own folder. Do not substitute `block_attention_full_0_23` or `oracle_cacheblend_full_0_23`.

```bash
# v8/180, arm F -> tab:p1 columns F and F=T text, tab:p2 F-T and G-F
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/F/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8_180/F/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/F/judge"

# v8base/180, arm F -> tab:p1 columns F and F=T text, tab:p2 F-T and G-F
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8base_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/F/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8base_180/F/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/F/judge"

# v8base_180_v2/10, arm F -> tab:p1 columns F and F=T text, tab:p2 F-T and G-F
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_10" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/F/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_10/F/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/F/judge"

# v8base_180_v2/20, arm F -> tab:p1 columns F and F=T text, tab:p2 F-T and G-F
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_20" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/F/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_20/F/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/F/judge"

# v8base_180_v2/30, arm F -> tab:p1 columns F and F=T text, tab:p2 F-T and G-F
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/F/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_30/F/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/F/judge"

# v8anchor/30, arm F -> tab:p1 columns F and F=T text, tab:p2 F-T and G-F
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8anchor_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/F/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8anchor_30/F/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/F/judge"
```

## Step 4: LoCoMo

- Launch only this step: `STEPS=4 bash run_extended.sh`. Default order for the script is 4, 5, 3.
- Runs: 24 arms in 12 processes. Nothing reused. Estimate: 8.0 h (`docs/benchmarks.md`).
- Fills: tab:p4.
- Read: `summary.arms.<arm>.non_abs_ans_f1` and `.non_abs_contains_gold`, `.avg_answer_words` in `$OUT_ROOT/locomo/<key>/{global,full}/external_suite_report.json`. Intervals that resample conversations come from `collect_results.py`. Settings match the LongMemEval runs and the external-benchmark command in `champion_base_r32_fa5_plus22_150_kv50_text50_w21v2.md`.
- The sample I built with the repo code has 388 answerable and 112 adversarial questions across 10 conversations. Ten clusters make these intervals coarse.
- The upstream LoCoMo dataset license is CC BY-NC 4.0 (Mindfall's commercial-clean training playbook excludes CC-BY-NC data from training artifacts). LoCoMo data is not shipped in this repository; users running Step 4 download it directly from its upstream source under its original license.

```bash
curl -fL https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json -o "$LOCOMO_DATA"
sha256sum "$LOCOMO_DATA"   # 79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4 when checked

# Recommended before spending GPU time (simple screen, untested on your training data):
V="$DATA_ROOT/v44_balanced_v7"
python3 patches/overlap_check.py "$LOCOMO_DATA" "$V/p4_approach1_sft_v44_balanced_v7_docs_train.jsonl.gz" "$V/ood288_v7.jsonl" "$V/multidoc_conflict_sft_v3.jsonl" "$V/student_v8base180_synth600_v1.jsonl"
```

```bash
python "$TRAIN_DIR/eval_external_public_suite.py" --build-manifest --benchmark locomo --input-path "$LOCOMO_DATA" --output-manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --n-examples 500 --seed 42

# v8/180: T, G, Q together, then F
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --retriever-dir "$RETRIEVER_DIR" --arms prompt_text_rag,mongrel_kv_bf16,mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v8_180/global"
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v8_180/full"

# v8base/180: T, G, Q together, then F
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v8base_180" --retriever-dir "$RETRIEVER_DIR" --arms prompt_text_rag,mongrel_kv_bf16,mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v8base_180/global"
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v8base_180" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v8base_180/full"

# v8base_180_v2/10: T, G, Q together, then F
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_10" --retriever-dir "$RETRIEVER_DIR" --arms prompt_text_rag,mongrel_kv_bf16,mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v2_10/global"
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_10" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v2_10/full"

# v8base_180_v2/20: T, G, Q together, then F
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_20" --retriever-dir "$RETRIEVER_DIR" --arms prompt_text_rag,mongrel_kv_bf16,mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v2_20/global"
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_20" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v2_20/full"

# v8base_180_v2/30: T, G, Q together, then F
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_30" --retriever-dir "$RETRIEVER_DIR" --arms prompt_text_rag,mongrel_kv_bf16,mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v2_30/global"
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_30" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v2_30/full"

# v8anchor/30: T, G, Q together, then F
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v8anchor_30" --retriever-dir "$RETRIEVER_DIR" --arms prompt_text_rag,mongrel_kv_bf16,mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v8anchor_30/global"
python -u "$TRAIN_DIR/eval_external_public_suite.py" --eval --benchmark locomo --manifest "$OUT_ROOT/locomo/locomo_500.jsonl" --model "$BASE_MODEL" --adapter-path "$CKPT_v8anchor_30" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/locomo/v8anchor_30/full"
```

## Step 5: frozen base

- Launch only this step: `STEPS=5 bash run_extended.sh`.
- Runs: 4. Estimate: 56 min. With `BASE_MODE=reuse` and `SAVED_BASE_DIR=/dir/with/old/outputs` it is 2 runs (F, G), about 28 min.
- Fills: tab:p5. No `--adapter-path`.
- Read in `$OUT_ROOT/lme/base/<arm>/judge/longmemeval_judge_report.json`, under `arms.<arm>`: `judge_accuracy_overall`, `judge_accuracy_non_abs`, `judge_accuracy_abs_only` x 30, `false_abstention_rate`. Regenerated T and Q may differ slightly from the numbers printed in the draft; report the new ones.

```bash
# frozen base, arm T -> tab:p5 column T
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms prompt_text_rag --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/base/T/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/base/T/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms prompt_text_rag --judge-baseline-arm prompt_text_rag --bf16 --output-dir "$OUT_ROOT/lme/base/T/judge"

# frozen base, arm G -> tab:p5 column G
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/base/G/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/base/G/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/base/G/judge"

# frozen base, arm Q -> tab:p5 column Q
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/base/Q/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/base/Q/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/base/Q/judge"

# frozen base, arm F -> tab:p5 column F
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/base/F/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/base/F/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/base/F/judge"
```

## Step 3: dose response

- Runs: 18 over three points. Estimate: 4.2 h (1.4 h today, 2.8 h patched). G and F endpoints are reused from steps 1 and 2.
- Read: `arms.<arm>.judge_accuracy_overall` in `$OUT_ROOT/lme/<key>/{L22,A,B}/judge/longmemeval_judge_report.json`.

### Works today: +layer 22

`STEPS=3 bash run_extended.sh`. This arm always uses layers 5, 11, 17, 22, 23 whatever `--scope` says.

```bash
# v8/180, +layer 22 -> tab:p3
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_fa_plus_22_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/L22/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8_180/L22/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_fa_plus_22_bf16 --judge-baseline-arm mongrel_kv_fa_plus_22_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/L22/judge"

# v8base/180, +layer 22 -> tab:p3
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8base_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_fa_plus_22_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/L22/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8base_180/L22/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_fa_plus_22_bf16 --judge-baseline-arm mongrel_kv_fa_plus_22_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/L22/judge"

# v8base_180_v2/10, +layer 22 -> tab:p3
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_10" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_fa_plus_22_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/L22/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_10/L22/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_fa_plus_22_bf16 --judge-baseline-arm mongrel_kv_fa_plus_22_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/L22/judge"

# v8base_180_v2/20, +layer 22 -> tab:p3
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_20" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_fa_plus_22_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/L22/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_20/L22/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_fa_plus_22_bf16 --judge-baseline-arm mongrel_kv_fa_plus_22_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/L22/judge"

# v8base_180_v2/30, +layer 22 -> tab:p3
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_fa_plus_22_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/L22/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_30/L22/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_fa_plus_22_bf16 --judge-baseline-arm mongrel_kv_fa_plus_22_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/L22/judge"

# v8anchor/30, +layer 22 -> tab:p3
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8anchor_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_fa_plus_22_bf16 --scope fa_5_11_17_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/L22/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8anchor_30/L22/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_fa_plus_22_bf16 --judge-baseline-arm mongrel_kv_fa_plus_22_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/L22/judge"
```

### Needs the patch (UNTESTED): Subset A and Tail B

`patches/step3_sweep.patch` adds the scope `paper_fa_plus_21_22` and the flag `--local-tail-tokens N`. For the tail it masks older document tokens on sliding layers only, including shared consumers, so all layers keep one length. The mask is off during the startup gate. These names exist only in the patched copy.

```bash
bash patches/apply_patch.sh              # patches a copy in $OUT_ROOT/patched/train; your checkout is untouched
bash patches/run_step3_patched.sh smoke  # CPU mask test, then six questions four ways
bash patches/run_step3_patched.sh        # the 12 runs
```

To undo: `rm -rf "$OUT_ROOT/patched"`. The patch applies cleanly to the reviewed code, but it has not run on a model.

```bash
# v8/180, Subset A (layers 21 and 22)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope paper_fa_plus_21_22 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/A/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8_180/A/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/A/judge"
# v8/180, Tail B (last 128 tokens on local layers)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --local-tail-tokens 128 --output-dir "$OUT_ROOT/lme/v8_180/B/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8_180/B/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/B/judge"

# v8base/180, Subset A (layers 21 and 22)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8base_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope paper_fa_plus_21_22 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/A/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8base_180/A/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/A/judge"
# v8base/180, Tail B (last 128 tokens on local layers)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8base_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --local-tail-tokens 128 --output-dir "$OUT_ROOT/lme/v8base_180/B/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8base_180/B/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/B/judge"

# v8base_180_v2/10, Subset A (layers 21 and 22)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_10" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope paper_fa_plus_21_22 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/A/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_10/A/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/A/judge"
# v8base_180_v2/10, Tail B (last 128 tokens on local layers)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_10" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --local-tail-tokens 128 --output-dir "$OUT_ROOT/lme/v2_10/B/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_10/B/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/B/judge"

# v8base_180_v2/20, Subset A (layers 21 and 22)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_20" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope paper_fa_plus_21_22 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/A/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_20/A/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/A/judge"
# v8base_180_v2/20, Tail B (last 128 tokens on local layers)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_20" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --local-tail-tokens 128 --output-dir "$OUT_ROOT/lme/v2_20/B/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_20/B/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/B/judge"

# v8base_180_v2/30, Subset A (layers 21 and 22)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope paper_fa_plus_21_22 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/A/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_30/A/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/A/judge"
# v8base_180_v2/30, Tail B (last 128 tokens on local layers)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --local-tail-tokens 128 --output-dir "$OUT_ROOT/lme/v2_30/B/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_30/B/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/B/judge"

# v8anchor/30, Subset A (layers 21 and 22)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8anchor_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope paper_fa_plus_21_22 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/A/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8anchor_30/A/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/A/judge"
# v8anchor/30, Tail B (last 128 tokens on local layers)
python -u "$OUT_ROOT/patched/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8anchor_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_bf16 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --local-tail-tokens 128 --output-dir "$OUT_ROOT/lme/v8anchor_30/B/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8anchor_30/B/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_bf16 --judge-baseline-arm mongrel_kv_bf16 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/B/judge"
```

## Step 6: statistics and second judge

`bash run_step6.sh`. No new generation; it reuses T and Q from steps 1 and 2. Fills tab:p6.

- Intervals and McNemar: computed from stored verdicts by `collect_results.py`, at no GPU cost.
- Matched abstention: `python3 patches/matched_abstention.py --out-root "$OUT_ROOT"` writes `$OUT_ROOT/matched_abstention.json`. Nothing to apply. It is checked on synthetic data only.
- Second judge: 12 passes, 6,000 verdicts, written to `$OUT_ROOT/judge2/<key>/<arm>/judge/`. Get the model first with `hf download microsoft/phi-4`. Whether phi-4 returns valid yes/no verdicts through this judge code is untested; `run_step6.sh` stops on the first pass with invalid verdicts.
- For a hosted second judge set `JUDGE2_BACKEND=openai JUDGE2_BASE_URL=... JUDGE2_MODEL=... JUDGE2_API_KEY_ENV=<env var name>`.

```bash
# v8/180
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8_180/T/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms prompt_text_rag --judge-baseline-arm prompt_text_rag --bf16 --output-dir "$OUT_ROOT/judge2/v8_180/T/judge"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8_180/Q/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/judge2/v8_180/Q/judge"

# v8base/180
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8base_180/T/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms prompt_text_rag --judge-baseline-arm prompt_text_rag --bf16 --output-dir "$OUT_ROOT/judge2/v8base_180/T/judge"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8base_180/Q/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/judge2/v8base_180/Q/judge"

# v8base_180_v2/10
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_10/T/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms prompt_text_rag --judge-baseline-arm prompt_text_rag --bf16 --output-dir "$OUT_ROOT/judge2/v2_10/T/judge"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_10/Q/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/judge2/v2_10/Q/judge"

# v8base_180_v2/20
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_20/T/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms prompt_text_rag --judge-baseline-arm prompt_text_rag --bf16 --output-dir "$OUT_ROOT/judge2/v2_20/T/judge"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_20/Q/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/judge2/v2_20/Q/judge"

# v8base_180_v2/30
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_30/T/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms prompt_text_rag --judge-baseline-arm prompt_text_rag --bf16 --output-dir "$OUT_ROOT/judge2/v2_30/T/judge"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_30/Q/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/judge2/v2_30/Q/judge"

# v8anchor/30
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8anchor_30/T/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms prompt_text_rag --judge-baseline-arm prompt_text_rag --bf16 --output-dir "$OUT_ROOT/judge2/v8anchor_30/T/judge"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8anchor_30/Q/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model microsoft/phi-4 --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/judge2/v8anchor_30/Q/judge"
```

If only reuse-based statistics are wanted before any GPU run, `bash run_mvp.sh --plan` imports the saved arms, and then `run_step6.sh` or the collector works.

## Collecting results

```bash
python3 collect_results.py --out-root "$OUT_ROOT" | tee "$OUT_ROOT/RESULTS.md"
```

The run scripts do this automatically. Missing arms print as n/a. Expect a few CPU minutes with everything filled in. Check the Warnings section and the margin checks.

## UNCONFIRMED items

1. **Value of `ROOT`.** Recipes use a placeholder; `/path/to/workspace` is only an example from an older doc. Check where `models/`, `ckpts/` and `runs/` live on your worker. Some workers used a flat `code_mixed` folder instead of `train/`; if so set `TRAIN_DIR`.
2. **Commands, scope and location of the existing Q and G runs.** Confirm in each saved `longmemeval_s_report.json` that `run_config.scope` is `fa_5_11_17_23`. Reuse enforces this.
3. **Whether saved outputs still exist** on this worker. `run_mvp.sh --plan` tells you.
4. **Judge used for reused verdicts.** Judge reports do not record the judge model. Reuse relies on matching the ledger count; confirm those runs used Qwen2.5-14B-Instruct.
5. **Location and evaluator version of the old frozen-base outputs.** Relevant only for `BASE_MODE=reuse`.
6. **Python package versions and minimum VRAM.** Compare with `pip freeze` on an original worker.
7. **Original LoCoMo manifest location.** None is recorded in the files I read, so the manifest is rebuilt. If you have the old one, compare its question IDs with the new one.
8. **LoCoMo content leak check** against the training data has not been done.
9. **Smoke-test and full runs have not been executed on a GPU.** Commands were checked against the real argument parsers, and the scripts were exercised end to end with a mock evaluator.
