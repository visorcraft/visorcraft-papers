# Held-out retrieval profiles

Use the development root for all commands. Existing output files cause
`hybrid.py` to skip a run. The release binary and the development root both
use the retrieval workspace target directory.

```bash
B=$MONGRELDB_BENCH_ROOT/retrieval_stack
export FV_ROOT="$B/dev" CARGO_TARGET_DIR="$B/cargo_target" CARGO_NET_OFFLINE=true
cd "$B/round2/code"
(cd adapter && cargo build --release)
"$B/.venv/bin/python" check_rrf.py
for system in mongreldb_rrf1 mongreldb_lex mongreldb_stack mongreldb_stackrr
do
    for split in fiqadev scifactdev nfcorpusdev
    do
        "$B/.venv/bin/python" hybrid.py "$system" "$split" 0 full
    done
    "$B/.venv/bin/python" hybrid.py "$system" fiqadev 0 scoped
done
"$B/.venv/bin/python" hybrid.py sqlitevec_rrf1 nfcorpusdev 0 full
```

The profiles use `results/frozen_config.json` under the retrieval workspace.
The adapter checks model IDs and revisions against the service manifest,
hashes local model and tokenizer files, and registers trusted providers.
The loopback service at `127.0.0.1:58711` must already be running for both
stack profiles. The transport is for this benchmark only. Only document
encoding requests use cached output. Each learned search calls the live
query encoder once. The reranked profile makes one additional ordered
batch call for a nonempty prefix. The adapter does no candidate joins,
normalization, clipping of model terms or reranking.

| System | Output legs and search settings |
| --- | --- |
| `mongreldb_rrfN` | Hybrid only. Existing MiniLM and BM25 at depth 50 with equal weights and RRF constant N. |
| `mongreldb_stack` | Hybrid with MiniLM, BM25 and Granite at depth 100 and weights 0.50, 0.25 and 0.25. Full mode also runs Granite alone as sparse. |
| `mongreldb_stackrr` | Hybrid only. The engine reranks the top 20 using 0.75 scaled fusion and 0.25 scaled BGE logits. |
| `mongreldb_lex` | Sparse only. The engine reranks 50 BM25 results with a 0.30 adjacent-pair bonus. |

Each new MongrelDB row records milliseconds in the provider callbacks
(`provider_ms`, including model transport), in the rest of the database
search (`engine_ms`), and end to end (`ms`, including the Python RPC).
Use `hybrid.py`'s linear-gain nDCG@10 for all queries. Scoped mode applies
the existing seed layout, bitmap prefilter and row policy.

## RRF constant verification

All suffixes use positive integer N with target contribution
`1 / (N + one_based_rank)`. The competitor variants run only hybrid.
Existing candidate cutoffs and backend ordering are preserved.

- `pgvector_rrfN` uses N with one-based SQL `row_number()` on vectors
  and `rank()` on text. Text ties share a rank and can leave gaps.
- `lancedb_rrfN` uses K equal to N. LanceDB 0.42.1 in
  `lancedb/rerankers/rrf.py` requires K greater than zero, enumerates both
  lists from one and sorts by descending relevance.
- `qdrant_rrfN` sends k equal to N plus one. In qdrant-client 1.21.0,
  `qdrant_client/hybrid/fusion.py` enumerates from zero, uses
  `1 / (position + k)` at unit weight and defaults to k equal to two.
  `qdrant_client/http/models/models.py` declares an optional integer
  without a lower bound. The gRPC field is uint32. This harness sends
  at least two and rejects overflow. Qdrant retains the existing sparse
  vectors. Server behavior and minimum k were not independently tested.
- `sqlitevec_rrfN` and `sqlitevec_partrrfN` use N plus one plus the
  zero-based position in `rrf_merge`, with ascending ID for ties.
  The latter retains the existing ACL partition key.

`check_rrf.py` uses tiny in-memory lists and installed ranking functions.
It checks scores, cutoff behavior and system selection without a database
or a container. These checks do not establish cross-engine rankings.
