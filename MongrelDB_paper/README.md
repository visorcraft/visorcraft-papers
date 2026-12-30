# MongrelDB™ Paper Reproduction Kit

Benchmark harness, Rust adapter crates, dataset preparation scripts, and per-query raw results tooling for the **MongrelDB™** retrieval contracts paper (*"Retrieval Contracts: Verifiable Guarantees for Hybrid Search Under LLM Workloads in MongrelDB"*).

> **Note:** This directory reproduces the **MongrelDB™** database retrieval-contract benchmarks. For the separate **Mindfall™ / MongrelKV™** (`MHSP` / `CHSP`) KV-state memory paper, see [`../MongrelKV_paper/`](../MongrelKV_paper/).

## Licensing & Trademarks

- **Harness Code, Rust Adapters & Scripts (this directory):** Dual-licensed under **`MIT OR Apache-2.0`** ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)), matching MongrelDB.
- **Raw Per-Query Results & Summaries Dataset (`mongreldb_paper_results_v1.tar.gz`):** Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** ([`../LICENSE-CC-BY-4.0`](../LICENSE-CC-BY-4.0), attribution/citation required).
- **Third-Party Benchmark Datasets:** No dataset corpora are shipped here; [BEIR](https://github.com/beir-cellar/beir) ([FiQA](https://sites.google.com/view/fiqa/), [SciFact](https://github.com/allenai/scifact)) and [HotpotQA](https://hotpotqa.github.io/) retain their original upstream licenses.
- **Trademarks:** **MongrelDB™**, **Mindfall™**, and **MongrelKV™** are trademarks of VisorCraft. See [`../TRADEMARKS.md`](../TRADEMARKS.md).

---

## Pinned MongrelDB Engine Commits

Clone [`https://github.com/visorcraft/mongreldb`](https://github.com/visorcraft/mongreldb) and point `MONGRELDB_REPO` (or `$MONGRELDB_BENCH_ROOT/src`) to the commit matching each benchmark phase:

| Phase / Experiment | MongrelDB Commit | What It Measures |
|---|---|---|
| **Accuracy & latency (engine-native retrieval stack)** | **`13d0082`** (`13d0082520c9f7a71b21e036390e0242a964a415`) | Same-pipeline RRF-1 (Comparison A) and engine-native 3-leg z-score stack (`MiniLM + BM25 + Granite sparse`) + `BGE` cross-encoder rerank (Comparison B) on BEIR FiQA, BEIR SciFact, and scoped FiQA (`40,404` queries, `0` errors, `0` out-of-scope hits) |
| **Correctness & consistency reruns** | **`8abf489`** | Consistency reruns across Exp 1 permission-scoped churn, hybrid churn (`600` commits), time-travel (`AS OF EPOCH` + RLS), BM25 probe, and embedding identity probes (`retrieval_stack/round2/logs/consistency_8abf489/run.sh`, `fixes_verify_pass2/results/consistency_8abf489/run_exp1.sh`) |
| **Pass-2 verification probes** | **`3793d4c`** (`3793d4c36c901e902b6fe033b15aa5df35478f5a`) | Owner-transfer (`exp1b_transfer.py`), `525` filtered underfill queries (`underfill.py`), embedding identity (`idprobe`/`idstored`), encryption-at-rest (`enc.py`), SQL `AS OF EPOCH` (`asof_sql/`), and built-in BM25 probes |
| **Initial Round 1 & Round 2 baseline** | **`f448035`** (`v0.70.4`, `f448035d0d9f0b04ff11b2bc7aab14fd6afc4186`) | Original Round 1 (Exp 1 churn + Exp 2 post-ack LLM answers) and Round 2 baseline runs |

---

## Competitor Versions & Reference Hardware

Recorded verbatim in `round1/results/environment.txt` inside `mongreldb_paper_results_v1.tar.gz`:

- **Competitor Engines:**
  - **PostgreSQL + pgvector:** PostgreSQL `17.12` (Debian `17.12-1.pgdg13+1`), `pgvector 1.0.0` (`docker.io/pgvector/pgvector:pg17`), `psycopg 3.3.11`, `pgvector 0.5.1` (`hnsw.iterative_scan=strict_order`, `shared_buffers=2GB`, `maintenance_work_mem=1GB`, `synchronous_commit=on`)
  - **LanceDB:** `lancedb 0.42.1`, `pylance 15.0.0`, `pyarrow 27.0.0` (HnswFlat + FTS/RRFReranker/LinearCombination)
  - **Qdrant:** `qdrant 1.21.0` (commit `59dc45d1027ff33546093a6448b28a53d719544b`, `docker.io/qdrant/qdrant:latest`, gRPC), `qdrant-client 1.21.0`
  - **SQLite + sqlite-vec + FTS5:** SQLite `3.53.1`, `sqlite-vec 0.1.9` (WAL mode)
- **Embedding, Sparse, Reranker & LLM Models:**
  - Dense embeddings: `sentence-transformers/all-MiniLM-L6-v2` (rev `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, `384`-d L2-normalized)
  - Learned sparse: `ibm-granite/granite-embedding-30m-sparse` (rev `ad82b1fd09541c998c8d45045d601c51fdb8a9b7`)
  - Cross-encoder reranker: `BAAI/bge-reranker-base` (rev `2cfc18c9415c912f9d8155881c133215df768a70`)
  - Exp 2 answer LLM: `Qwen3-4B-Instruct-2507-Q6_K.gguf` (`sha256: cd7b21b38b3e7140...`) via `llama-server`
- **Toolchain & Reference Workstation:**
  - Rust `rustc 1.100.0`, Python `3.12`, `torch 2.16.0`, `sentence-transformers 6.3.0`, `numpy 2.6.0`, Podman `6.2.1`
  - `16`-core Intel Core Ultra 9 386H, `62 GiB` RAM, NVIDIA GeForce RTX 5080 Laptop GPU (`16,303 MiB`), Linux `7.4` (`x86_64`)

---

## Experiments Overview

1. **Round 1 (`code/`):**
   - **Exp 1 (`exp1.py`, `exp1b_transfer.py`):** Permission-scoped dense vector search under concurrent churn (`none`, `low`, `high`) across `4` readers + `1` writer (`7,200` queries/system, `3` seeds), checking stale hits, cross-tenant leakage, mixed snapshots, underfill, and tie-tolerant Recall@10, plus single-row atomic owner-transfer (`800` queries).
   - **Exp 2 (`exp2_retrieve.py`, `exp2_answer.py`, `exp2_extra.py`):** End-to-end LLM answers immediately after acknowledged updates/revocations/deletes (`560` post-ack + `280` concurrent-write questions).
2. **Round 2 (`round2/code/`):**
   - Filtered hybrid retrieval (`hybrid.py`, `420` scoped queries × `3` seeds across `50%`, `10%`, `1%`, `0.1%` selectivity + unfiltered BEIR SciFact/FiQA), hybrid consistency under churn (`churn.py`, `churn_fixed.py`), snapshot time-travel (`timetravel.py`), embedding-model identity enforcement (`identity.py`, `adapter/src/identity.rs`), `525`-query underfill & explanation trace (`underfill.py`), and AES-256-GCM encryption at rest (`enc.py`).
3. **Retrieval Stack & Held-Out Study (`retrieval_stack/`):**
   - Held-out ablation study (`retrieval_stack/study/`, frozen in `frozen_config.json` on FiQA dev, SciFact train, and NFCorpus dev before test runs).
   - Comparison A (same-pipeline RRF-1, `50` candidates/leg) and Comparison B (MongrelDB 3-leg z-score stack + optional BGE top-20 rerank vs each competitor's held-out optimal native fusion in `retrieval_stack/bench/`).
4. **Pass-2 Verification Probes & Consistency Reruns (`fixes_verify_pass2/`, `consistency_8abf489/`):**
   - Built-in BM25 probes, identity probes (`idprobe`, `idstored`), SQL `AS OF EPOCH` with/without RLS (`asof_sql/`), and `8abf489` consistency reruns.

---

## Public Datasets & Hash Verification (No Corpora Committed)

No raw corpora, embeddings, or model weights are committed to this repository. Recorded dataset manifests live in [`data/exp1_meta.json`](data/exp1_meta.json) and [`round2/data/meta.json`](round2/data/meta.json):

| Dataset | Role | Size | Verified SHA-256 |
|---|---|---|---|
| **BEIR SciFact** (`scifact.zip`) | Round 2 & Retrieval Stack hybrid/churn/time-travel | `5,183` docs, `300` queries | `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165` |
| **BEIR FiQA** (`fiqa.zip`, 20k subset) | Round 2 & Retrieval Stack hybrid/underfill/encryption | `20,000` docs, `648` queries | `32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02` |
| **BEIR NFCorpus** (`nfcorpus.zip`) | Held-out dev split for `retrieval_stack/study/` | Held-out tuning split | Downloaded from BEIR public archive |
| **HotpotQA** (`distractor/validation-00000-of-00001.parquet`) | Round 1 Exp 1 (`34,000` docs × `4` versions, `2,000` queries) | `34,000` docs (`136k` versions) | `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6` |

Download and verify all public datasets against the recorded manifests:

```bash
export MONGRELDB_BENCH_ROOT="$(pwd)"
python3 scripts/prep_beir_datasets.py             # download, verify SHA-256, extract
python3 scripts/prep_beir_datasets.py --prepare   # also generate .f32/.sparse/.pkl via prep_exp1.py & round2/code/prep.py
```

---

## End-to-End Reproduction Commands

All scripts are parameterized via `MONGRELDB_BENCH_ROOT` (defaults to this directory) and `MONGRELDB_REPO` (local checkout of `visorcraft/mongreldb`):

```bash
export MONGRELDB_BENCH_ROOT="$(pwd)"
export MONGRELDB_REPO="/path/to/mongreldb"

# 1. Create Python environment & pull competitor containers (pgvector:pg17, qdrant:latest)
bash code/setup_env.sh

# 2. Download & prepare BEIR (SciFact, FiQA, NFCorpus) + HotpotQA datasets
.venv/bin/python scripts/prep_beir_datasets.py --prepare

# 3. Round 1 (check out MongrelDB at f448035 or 3793d4c into $MONGRELDB_BENCH_ROOT/src)
bash code/run_all.sh

# 4. Round 2 (hybrid, churn, time-travel, identity, underfill, encryption)
(cd round2/code/adapter && CARGO_TARGET_DIR="$MONGRELDB_BENCH_ROOT/cargo_target" cargo build --release)
bash code/containers.sh start
bash round2/code/run_hybrid.sh && bash round2/code/run_rest.sh && bash round2/code/run_extra.sh
.venv/bin/python round2/code/summarize.py
bash code/containers.sh stop

# 5. Retrieval Stack (check out MongrelDB at 13d0082 into $MONGRELDB_BENCH_ROOT/retrieval_stack/src)
.venv/bin/python retrieval_stack/models/fetch.py
.venv/bin/python retrieval_stack/models/model_server.py &
(cd retrieval_stack/round2/code/adapter && CARGO_TARGET_DIR="$MONGRELDB_BENCH_ROOT/retrieval_stack/cargo_target" cargo build --release)
bash retrieval_stack/bench/run_bench.sh
.venv/bin/python retrieval_stack/bench/summarize.py

# 6. Held-out ablation study (optional)
bash retrieval_stack/study/reproduce.sh

# 7. Pass-2 probes (check out MongrelDB at 3793d4c into $MONGRELDB_BENCH_ROOT/fixes_verify_pass2/src;
#    or 8abf489 for the consistency reruns below)
bash fixes_verify_pass2/run_build.sh
bash fixes_verify_pass2/run_probes.sh
bash fixes_verify_pass2/run_bench.sh
bash retrieval_stack/round2/logs/consistency_8abf489/run.sh
bash fixes_verify_pass2/results/consistency_8abf489/run_exp1.sh
```

---

## Fetching & Verifying the Raw Results Dataset (`paper-artifacts-v1`)

All per-query `.json.gz` logs, summary CSV/JSON tables, held-out ablation results (`ablation.json`), and probe outputs (448 files, `27.87 MiB` compressed, **CC BY 4.0**) are packaged as `mongreldb_paper_results_v1.tar.gz` (`sha256: 1be77fe63048b99d...`) in GitHub Release [`paper-artifacts-v1`](https://github.com/visorcraft/visorcraft-papers/releases/tag/paper-artifacts-v1) of `visorcraft/visorcraft-papers`:

```bash
./download_results.sh ./downloaded_results
(cd ./downloaded_results/mongreldb_paper_results_v1 && sha256sum -c SHA256SUMS)
```
