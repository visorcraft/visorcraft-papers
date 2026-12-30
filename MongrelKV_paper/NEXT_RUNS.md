# Next runs: quantized complete state (FQ, optional F8)

Brief for the agent running the MongrelKV evaluation jobs. It assumes the runs kit is installed and `env.sh` works on the same GPU worker that ran the MVP. Run everything from the kit folder.

## 1. What to run

| Arm | Folder | Meaning | Support | Arms | Estimated time |
|---|---|---|---|---|---|
| FQ (required) | `$OUT_ROOT/lme/<key>/FQ/` | All 24 KV layers, INT8 on layer 23, INT4 on the other 23 | Native, no patch | 6 | 2.3 to 2.6 h |
| F8 (optional) | `$OUT_ROOT/lme/<key>/F8/` | All 24 KV layers, uniform INT8 | Needs the UNTESTED patch | 6 | 2.3 to 2.6 h more |

Time is 23 to 26 minutes per arm, the rate observed on this worker during the MVP. Both sets together are 12 arms, 4.6 to 5.2 h sequential. Run F8 only if VisorCraft asks for it.

**Why no patch for FQ.** `eval_longmemeval_s.py` has no separate quantization or preset flag. The preset is the arm name. Q is `--arms mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23`. The function `build_l23q8_restq4_layer_bits` (line 1669) gives layer 23 8 bits and every other layer in `--scope` 4 bits, so changing only the scope to `full_0_23` produces FQ. The MongrelKV v2 codec accepts that layout. `memory_protocol.py` has no quantization settings.

**Why a patch for F8.** The evaluator has no uniform INT8 arm. `patches/uniform_int8.patch` adds `--paper-uniform-int8`, which sets all layers to 8 bits on the same code path and records `run_config.kv_uniform_bits = 8`. The arm name inside the F8 files therefore still reads `mongrel_kv_l23q8_restq4`.

Both arms use the same evaluator arm name as Q. Keep the folders separate and never merge these traces by arm name.

## 2. Install and queue

You need these files from the kit: `run_quant_full.sh` and `collect_results.py` (optional F8 `patches/uniform_int8.patch` is unshipped and not used in the paper's `T/F/G/Q/FQ` tables). Do not overwrite `env.sh` or any local edits. `common.sh` and `runlib.py` are unchanged.

1. Let the MVP finish. Do not stop or edit a running MVP script.
2. Install the files and update the collector (section 6).
3. Run the smoke test, then FQ.
4. Continue with step 5 (`STEPS=5 bash run_extended.sh`) and step 6 (`bash run_step6.sh`).

Recommended order, one command:

```bash
bash run_quant_full.sh smoke && bash run_quant_full.sh && STEPS=5 bash run_extended.sh && bash run_step6.sh
```

If step 5 or 6 is already running, let it finish or run FQ beside it.

**Running in parallel.** The kit scripts are sequential, but different arms write to different folders. The worker has 97.9 GiB and an arm uses about 21 GiB. Each judge (Qwen2.5-14B or phi-4) needs about 30 GB of weights. Keep at most two kit processes at once, for example FQ beside step 6, or two halves of FQ:

```bash
bash run_quant_full.sh smoke
CKPTS="v8_180 v8base_180 v2_10" nohup bash run_quant_full.sh > fq_a.out 2>&1 &
CKPTS="v2_20 v2_30 v8anchor_30" nohup bash run_quant_full.sh > fq_b.out 2>&1 &
```

Never start the same checkpoint and arm twice. Parallel throughput is UNCONFIRMED. If you run in parallel, rerun the collector once after everything has ended.

## 3. Smoke test

```bash
bash run_quant_full.sh smoke
```

It runs six questions on v8_180 into `$OUT_ROOT/smoke_quant/FQ/` and must print `SMOKE OK`. It checks that the config matches, the startup gate passed, the quantization diagnostic covers 24 layers and is finite, all six verdicts are valid, and the packed evidence matches F. It also prints the quantized-versus-full logit cosine and how many answers differ from F. There is no pass threshold for either. If the cosine looks very low (say below 0.9) or all six answers are wrong, report that before continuing.

Expanded commands:

```bash
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 6 --seed 42 --bf16 --output-dir "$OUT_ROOT/smoke_quant/FQ/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/smoke_quant/FQ/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/smoke_quant/FQ/judge"
```

## 4. The six FQ arms

```bash
nohup bash run_quant_full.sh > fq.out 2>&1 &
```

Rerunning resumes. These are the commands it executes. Use the script, because only the script validates outputs and writes the `source.json` and `DONE` files the collector needs.

```bash
# v8_180
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/FQ/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8_180/FQ/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/FQ/judge"

# v8base_180
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8base_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/FQ/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8base_180/FQ/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/FQ/judge"

# v2_10
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_10" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/FQ/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_10/FQ/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/FQ/judge"

# v2_20
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_20" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/FQ/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_20/FQ/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/FQ/judge"

# v2_30
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/FQ/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_30/FQ/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/FQ/judge"

# v8anchor_30
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8anchor_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/FQ/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8anchor_30/FQ/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/FQ/judge"
```

Do not add `--skip-startup-equiv-gate`. If a run fails, report the log from `$OUT_ROOT/logs/quant_full_*.log`.

## 5. Optional F8 arms (UNTESTED patch)

```bash
bash run_quant_full.sh int8-smoke   # copies $TRAIN_DIR to $OUT_ROOT/patched_int8/train, patches the copy, runs six questions
bash run_quant_full.sh int8
```

The original checkout is not modified. Do not commit the patch. To apply it by hand inside a scratch copy that contains `train/`: `git apply /path/to/patches/uniform_int8.patch`.

Smoke test:

```bash
python -u "$OUT_ROOT/patched_int8/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 6 --seed 42 --bf16 --paper-uniform-int8 --output-dir "$OUT_ROOT/smoke_quant/F8/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/smoke_quant/F8/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/smoke_quant/F8/judge"
```

Full runs:

```bash
# v8_180
python -u "$OUT_ROOT/patched_int8/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --paper-uniform-int8 --output-dir "$OUT_ROOT/lme/v8_180/F8/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8_180/F8/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v8_180/F8/judge"

# v8base_180
python -u "$OUT_ROOT/patched_int8/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8base_180" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --paper-uniform-int8 --output-dir "$OUT_ROOT/lme/v8base_180/F8/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8base_180/F8/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v8base_180/F8/judge"

# v2_10
python -u "$OUT_ROOT/patched_int8/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_10" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --paper-uniform-int8 --output-dir "$OUT_ROOT/lme/v2_10/F8/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_10/F8/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v2_10/F8/judge"

# v2_20
python -u "$OUT_ROOT/patched_int8/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_20" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --paper-uniform-int8 --output-dir "$OUT_ROOT/lme/v2_20/F8/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_20/F8/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v2_20/F8/judge"

# v2_30
python -u "$OUT_ROOT/patched_int8/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v2_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --paper-uniform-int8 --output-dir "$OUT_ROOT/lme/v2_30/F8/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v2_30/F8/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v2_30/F8/judge"

# v8anchor_30
python -u "$OUT_ROOT/patched_int8/train/eval_longmemeval_s.py" --model "$BASE_MODEL" --adapter-path "$CKPT_v8anchor_30" --dataset-path "$LME_DATA" --retriever-dir "$RETRIEVER_DIR" --arms mongrel_kv_l23q8_restq4 --scope full_0_23 --pack-order u_shape --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 --max-examples 0 --seed 42 --bf16 --paper-uniform-int8 --output-dir "$OUT_ROOT/lme/v8anchor_30/F8/gen"
python -u "$TRAIN_DIR/eval_longmemeval_s.py" --dataset-path "$LME_DATA" --judge-predictions "$OUT_ROOT/lme/v8anchor_30/F8/gen/longmemeval_s_traces.jsonl" --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 --bf16 --output-dir "$OUT_ROOT/lme/v8anchor_30/F8/judge"
```

## 6. Updating collect_results.py

Pick one:

- Unmodified collector: replace `collect_results.py` with the updated copy.
- Locally edited collector: `patch -p1 --dry-run < collect_results_fq.patch && patch -p1 < collect_results_fq.patch` from the kit folder. If that fails, port the hunks by hand: add `FQ` and `F8` to `ARMS`, check `kv_uniform_bits` in `config_errors`, require 500 rows for them, keep `doc_tokens` in `load_arm`, and add the new report sections.

Check with `python3 -c "import collect_results as c; print(c.ARMS['FQ'])"`. The update must be in place before the smoke test, because `runlib.py` reads the arm table from this file.

Do not edit `results.json` by hand. Regenerate it:

```bash
python3 collect_results.py --out-root "$OUT_ROOT" > "$OUT_ROOT/RESULTS_quant.md"
```

## 7. Expected outputs

Per arm, in `$OUT_ROOT/lme/<key>/FQ/` (or `F8/`):
- `gen/longmemeval_s_traces.jsonl`: 500 rows.
- `gen/longmemeval_s_report.json`: `status` final, `run_config.scope` full_0_23, `startup_equiv_passed` true. F8 also has `run_config.kv_uniform_bits` 8.
- `judge/longmemeval_judge_traces.jsonl` and `judge/longmemeval_judge_report.json`. Metrics are under `arms.mongrel_kv_l23q8_restq4`: `judge_accuracy_overall`, `judge_accuracy_non_abs`, `judge_accuracy_abs_only`, `false_abstention_rate`.
- `source.json` and `DONE`.

`RESULTS_quant.md` gains a "Quantized complete state" section and a storage table. In `results.json`, `arms["<key>/FQ"]` holds the metrics, `fq["<key>"]` holds the contrasts FQ-F, FQ-T, FQ-G, Q-FQ and `interaction` = (Q-G) - (FQ-F), and `storage` holds sizes. Send back both files.

If you ran the expanded commands without the script, register each finished arm like this:

```bash
k=v8_180; a=FQ; d="$OUT_ROOT/lme/$k/$a"
python3 runlib.py mark "$d" "$a" 500 && python3 runlib.py drift "$k" "$a" && python3 runlib.py finish "$k" "$a"
```

## 8. Storage, for context

| Arm | Layers and precision | Bytes/token | vs G | MiB at 2,048 tokens | MiB at 2,048, local capped at 512 (hypothetical) |
|---|---|---:|---:|---:|---:|
| G | 4 global, BF16 | 16,384 | 1.00x | 32.00 | 32.00 |
| Q | 4 global, L23 INT8, rest INT4 | 5,632 | 0.34x | 11.00 | 11.00 |
| F | 24 layers, BF16 | 57,344 | 3.50x | 112.00 | 52.00 |
| FQ (new) | 24 layers, L23 INT8, other 23 INT4 | 17,152 | 1.05x | 33.50 | 16.63 |
| F8 (optional) | 24 layers, INT8 | 30,464 | 1.86x | 59.50 | 27.63 |

Layout from `spec/MKKV-v2.md`: 2 KV heads; 4 global layers (5, 11, 17, 23) with head dim 512; 20 local layers with head dim 256 and a 512-token window. Per layer and token, K+V, including one FP16 scale per 32 values:

| Layer | BF16 | INT8 | INT4 |
|---|---:|---:|---:|
| Global | 4,096 | 2,176 | 1,152 |
| Local | 2,048 | 1,088 | 576 |

These are payload bytes, checked against the reference encoder. Header and descriptors add 108 to 596 bytes per page.

**Local layers are not truncated.** Neither the evaluator nor MongrelKV stores only the last 512 tokens. The evaluator prefills the whole packed prefix once (not chunk by chunk), captures every position on every layer, and requires one shared length. MongrelKV has a single `n_tokens` for all layers. The window is applied only in the attention mask. The capped column is therefore hypothetical: it assumes a different format that keeps the last 512 local tokens of the whole prefix. Strictly, 511 would suffice, because the mask keeps positions where k > q - 512.

FQ is 4.7% larger than G per token as stored. With capping, FQ equals G at about 549 tokens and is smaller beyond that. The evaluator simulates quantization and writes no MongrelKV pages, so these are computed sizes. One `full_0_23` page is limited to 2,340 tokens by the format's 256 MiB ceiling. The collector reports mean sizes from the actual `doc_tokens` and the largest prefix seen.

## 9. UNCONFIRMED

- No recorded full run of `mongrel_kv_l23q8_restq4` with `full_0_23` was found in the docs reviewed. The smoke test is the check.
- The F8 patch applies cleanly but has not run on a model. `run_quant_full.sh` and the collector changes were exercised only with a mock evaluator.
- Whether actual prefixes exceed 2,340 tokens, and the speed of parallel runs.
