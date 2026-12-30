<h1 align="center">VisorCraft Papers</h1>

<p align="center">
  <b>Official reproduction harnesses, frozen benchmark results, per-question evaluation traces, and release-artifact tooling for VisorCraft research papers.</b>
  <br />
  <a href="MongrelDB_paper/README.md">MongrelDB™ Retrieval Contracts</a> · <a href="MongrelKV_paper/README.md">MongrelKV™ / Mindfall™ Compressed-State Memory</a> · <a href="#paper-artifacts-v1-release-assets"><code>paper-artifacts-v1</code> Release Assets</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/code-MIT%20OR%20Apache--2.0-blue.svg" alt="Code: MIT OR Apache-2.0" />
  <img src="https://img.shields.io/badge/papers%2C%20figures%20%26%20results-CC%20BY%204.0-green.svg" alt="Papers, figures and results: CC BY 4.0" />
  <img src="https://img.shields.io/badge/release-paper--artifacts--v1-informational.svg" alt="Release: paper-artifacts-v1" />
</p>

---

## Papers Index

| Paper Directory | Paper / Benchmark Scope | Engine / Framework | Harness License | Results & Artifacts |
|---|---|---|---|---|
| [**`MongrelDB_paper/`**](MongrelDB_paper/README.md) | *Retrieval Contracts: Verifiable Guarantees for Hybrid Search Under LLM Workloads in MongrelDB* — permission-scoped vector search under churn, post-ack LLM answers, filtered hybrid (`RRF-1` & 3-leg `z`-score + `BGE` rerank), time-travel (`AS OF EPOCH`), embedding identity, underfill traces, encryption at rest | [**MongrelDB™**](https://github.com/visorcraft/mongreldb) (`13d0082`, `8abf489`, `3793d4c`, `f448035`) | Dual **`MIT OR Apache-2.0`** | [`download_results.sh`](MongrelDB_paper/download_results.sh) -> `mongreldb_paper_results_v1.tar.gz` (`CC BY 4.0`, `448` files) |
| [**`MongrelKV_paper/`**](MongrelKV_paper/README.md) | *MongrelKV™ / Mindfall™ (`MHSP` / `CHSP`)* — portable compressed KV/recurrent-state memory across Bolt E4B, Cascade 3-30B-A3B, and Qwen4-35B-A3B (`T/F/G/Q/FQ`, Frozen Base, `microsoft/phi-4` second judge, matched-abstention, `per_question/` 500-row traces) | [**Mindfall™ `v1.0.0`**](https://github.com/visorcraft/mindfall/releases/tag/v1.0.0) (`4688280`, `eval_longmemeval_s.py` `82f171b4`), [**MongrelKV™ `v1.0.0`**](https://github.com/visorcraft/MongrelKV/releases/tag/v1.0.0), [**TriPi™ `v3.0.0`**](https://github.com/visorcraft/tripi/releases/tag/v3.0.0), [**Experiment Registry**](https://github.com/visorcraft/mindfall-experiments) | Dual **`MIT OR Apache-2.0`** | [`per_question/`](MongrelKV_paper/per_question/MANIFEST.json) (`CC BY 4.0`) + [`download_adapters.sh`](MongrelKV_paper/download_adapters.sh) (`14` archives) |

---

## `paper-artifacts-v1` Release Assets

Large binary model weights and raw per-query benchmark archives are hosted on the [`paper-artifacts-v1`](https://github.com/visorcraft/visorcraft-papers/releases/tag/paper-artifacts-v1) GitHub Release (`15` SHA-256-verified archives):

1. **MongrelKV™ Paper Adapters & Dense Retriever (`14` archives):**
   - `11` Bolt E4B LoRA adapters + `1` Cascade 3-30B-A3B LoRA adapter (**OpenMDW-1.1**, NVIDIA attribution notices preserved)
   - `1` Qwen4-35B-A3B LoRA adapter (`qwen4_c2_ckpt35.tar.gz`, **Apache-2.0**, derived from `Qwen/Qwen4-35B-A3B`)
   - `1` Mindfall P2 dense retriever (`mindfall_p2_retriever.tar.gz`, **Apache-2.0**, derived from `BAAI/bge-base-en-v1.5` MIT)
   - Fetch & verify: `cd MongrelKV_paper && ./download_adapters.sh ./adapters`
2. **MongrelDB™ Paper Raw Results & Summaries Dataset (`1` archive):**
   - `mongreldb_paper_results_v1.tar.gz` (**CC BY 4.0**, `448` files covering Round 1, Round 2, `retrieval_stack/` Comparisons A & B, `ablation.json`, pass-2 probes, and `8abf489` consistency reruns)
   - Fetch & verify: `cd MongrelDB_paper && ./download_results.sh ./downloaded_results`

---

## License Matrix & Trademarks

This repository splits licensing by content type so code stays permissively dual-licensed and paper artifacts match arXiv's CC BY 4.0 license:

| Content Type | License | File |
|---|---|---|
| **Code** — benchmark harnesses, Rust adapters, reproduction, figure, and build scripts (`MongrelDB_paper/`, `MongrelKV_paper/*.{sh,py}`) | **MIT OR Apache-2.0** | [`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE) |
| **Paper text, figures, result summaries & per-question traces** — LaTeX, PDFs, Markdown summaries, JSON/CSV results, `MongrelKV_paper/per_question/`, `mongreldb_paper_results_v1.tar.gz` | **CC BY 4.0** (attribution required; matches arXiv CC BY 4.0) | [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) |
| **Bolt E4B & Cascade 3 LoRA adapters** (`paper-artifacts-v1`) | **OpenMDW-1.1** (NVIDIA notices preserved) | [`LICENSE-OPENMDW-1.1.txt`](LICENSE-OPENMDW-1.1.txt), [`MongrelKV_paper/NOTICE`](MongrelKV_paper/NOTICE) |
| **Qwen4-35B-A3B LoRA adapter & Mindfall P2 dense retriever** (`paper-artifacts-v1`) | **Apache-2.0** (upstream `Qwen/Qwen4-35B-A3B` Apache-2.0 & `BAAI/bge-base-en-v1.5` MIT notices preserved) | [`LICENSE-APACHE`](LICENSE-APACHE), [`MongrelKV_paper/NOTICE`](MongrelKV_paper/NOTICE) |

- **Third-Party Benchmark Datasets:** This repository ships only evaluation harnesses and result data — no third-party dataset corpora. Third-party benchmarks referenced by the harnesses retain their original upstream licenses: [LongMemEval](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned), [HotpotQA](https://hotpotqa.github.io/), and [BEIR](https://github.com/beir-cellar/beir) ([FiQA](https://sites.google.com/view/fiqa/) and [SciFact](https://github.com/allenai/scifact)).
- **Trademarks:** **MongrelDB™**, **MongrelKV™**, and **Mindfall™** are trademarks of VisorCraft (`https://visorcraft.com`). See [`TRADEMARKS.md`](TRADEMARKS.md) for permitted uses and restrictions.
- **Live Experiment Registry:** Full training history, causal knob deltas, Pareto frontiers, and retired hypotheses for Mindfall™ / MongrelKV™ live in [`visorcraft/mindfall-experiments`](https://github.com/visorcraft/mindfall-experiments).
