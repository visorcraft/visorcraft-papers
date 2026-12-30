# MongrelKV™ Paper Reproduction Kit

End-to-end reproduction scripts, frozen paper result summaries, verified per-question trace archives (`per_question/`), and release-asset download tooling for the **Mindfall™ / MongrelKV™** (`MHSP` / `CHSP`) paper.

- **Pinned Evaluator Source (`mindfall`):** [`https://github.com/visorcraft/mindfall`](https://github.com/visorcraft/mindfall) release **`v1.0.0`** (`4688280`, clean session-ID anonymized `train/eval_longmemeval_s.py` SHA-256 `82f171b40a2f7c4dbeb888df93fac0a77c2929cc1677d024db83ac6773307e79`, `anonymize_session_ids=True` `s01, s02, ...`, verified by `runlib.py preflight`).
- **Licensing:**
  - Scripts and code (`*.sh`, `*.py`): Dual **`MIT OR Apache-2.0`** ([`../LICENSE-MIT`](../LICENSE-MIT), [`../LICENSE-APACHE`](../LICENSE-APACHE))
  - Paper text, figures, results, and per-question trace archives (`RESULTS*.md`, `results*.json`, `per_question/`): **CC BY 4.0** ([`../LICENSE-CC-BY-4.0`](../LICENSE-CC-BY-4.0), attribution/citation required)
  - Release assets ([`paper-artifacts-v1`](https://github.com/visorcraft/visorcraft-papers/releases/tag/paper-artifacts-v1), 14 archives): Bolt E4B (`11`) & Cascade 3 (`1`) LoRA adapters under **OpenMDW-1.1** ([`LICENSE-OPENMDW-1.1.txt`](LICENSE-OPENMDW-1.1.txt)) with NVIDIA attribution notices; Qwen4-35B-A3B LoRA adapter (`qwen4_c2_ckpt35`, derived from `Qwen/Qwen4-35B-A3B` Apache-2.0) and Mindfall P2 dense retriever (`mindfall_p2_retriever`, derived from `BAAI/bge-base-en-v1.5` MIT) under **Apache-2.0** ([`../LICENSE-APACHE`](../LICENSE-APACHE); see [`NOTICE`](NOTICE))
  - Third-party datasets: No dataset corpora are shipped here; [LongMemEval](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) and [HotpotQA](https://hotpotqa.github.io/) retain their original upstream licenses.
  - Trademarks: [`../TRADEMARKS.md`](../TRADEMARKS.md)

## Quick Start

1. Download and verify all 14 `paper-artifacts-v1` release archives (13 LoRA adapters + `mindfall_p2_retriever`):
   ```bash
   ./download_adapters.sh "${ROOT}/adapters"
   ```
2. Clone [`https://github.com/visorcraft/mindfall`](https://github.com/visorcraft/mindfall) (`v1.0.0` / `4688280`, verifying `train/eval_longmemeval_s.py` SHA-256 `82f171b40a2f7c4d...`), copy `env.sh.example` to `env.sh`, point `ROOT` and `MINDFALL_DIR` to your local directories, and install `requirements-eval.txt`.
3. Follow [`RUNBOOK.md`](RUNBOOK.md) and [`NEXT_RUNS.md`](NEXT_RUNS.md):
   ```bash
   source ./env.sh
   bash run_mvp.sh                # 24 MVP arms: 6 checkpoints x (T, F, G, Q)
   bash run_quant_full.sh smoke   # FQ smoke sanity gate
   bash run_quant_full.sh         # 6 FQ arms: 24L L23-INT8 + rest-INT4
   STEPS=5 bash run_extended.sh   # Step 5: Frozen Base (T, F, G, Q)
   bash run_step6.sh              # Step 6: microsoft/phi-4 second judge (30 arms) + matched abstention
   ```

## Contents

| Artifact | Purpose |
|---|---|
| `RUNBOOK.md`, `NEXT_RUNS.md` | Full operator runbooks for MVP (`T/F/G/Q`), `FQ`, Step 5 Frozen Base, and Step 6 `phi-4` second judge |
| `run_mvp.sh`, `run_quant_full.sh`, `run_extended.sh`, `run_step6.sh`, `common.sh`, `runlib.py` | Battle-tested resumable bash/Python runners with preflight SHA-256 verification and drift checks |
| `collect_results.py`, `collect_phi4_full.py`, `patches/matched_abstention.py` | Deterministic paper table & paired bootstrap / Cohen's kappa / matched-abstention aggregators |
| `download_adapters.sh`, `adapters_SHA256SUMS`, `adapters_manifest.json` | Verifiable downloader & checksums for all 14 `paper-artifacts-v1` GitHub Release archives (13 LoRA adapters + `mindfall_p2_retriever`) |
| `RESULTS.md`, `RESULTS_quant.md`, `results.json`, `RESULTS_phi4_full.md`, `results_phi4_full.json`, `matched_abstention.json` | Frozen paper outputs across Bolt MVP + `FQ` + Step 5 + Step 6 (`phi-4`) + matched abstention |
| `per_question/` | Gzipped (`.jsonl.gz`) per-question 500-row judge/eval traces across Bolt, Cascade 3, and Qwen4 (`MANIFEST.json` + `SHA256SUMS`) |
