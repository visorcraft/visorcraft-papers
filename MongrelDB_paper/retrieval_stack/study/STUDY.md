# Held-out retrieval study

**Freeze the three-leg stack for quality and use RRF constant 1 for the fair two-leg comparison.** The stack increased macro nDCG@10 by **0.0440** over the current engine hybrid, with paired 95% CI **[0.0363, 0.0515]**. BGE reranking added **0.0082 [0.0051, 0.0113]** at substantial cost. Use it as a separate option. The lexical profile also warrants an opt-in. Keep existing public defaults.

[Locked settings](frozen_config.json) · [Ablations and intervals (`ablation.json` in `mongreldb_paper_results_v1.tar.gz`)](../../README.md#fetching--verifying-the-raw-results-dataset-paper-artifacts-v1) · [Implementation plan](PLAN.md)

The lock has SHA-256 `a4f97068b4319b7a454213669fae31891aac0aafdb802e19916cf9f288e2a417`. It applies across datasets and scopes. Do not revise it after test results. No test data or earlier per-query results were accessed. These are MongrelDB development results. They cannot establish a five-engine test ranking.

## Results and decisions

| Configuration | FiQA dev | SciFact train | NFCorpus dev | Macro | FiQA scoped |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current BM25 | .34603 | .70006 | .29856 | .44822 | .63935 |
| Lexical only, adjacent pairs | .35519 | .70368 | .29886 | .45258 | .64641 |
| Current dense | .47484 | .65784 | .29684 | .47651 | .75646 |
| Current BM25 + dense, RRF60 | .45483 | .71593 | .32211 | .49762 | .72994 |
| Fair BM25 + dense, RRF1 | .48201 | .72942 | .32398 | .51181 | .75371 |
| **Stack** | **.52440** | **.75435** | **.34606** | **.54160** | **.77579** |
| **Stack with BGE** | **.53258** | **.76391** | **.35290** | **.54980** | **.77756** |

| Paired nDCG@10 gain and 95% CI | FiQA | SciFact | NFCorpus |
| --- | --- | --- | --- |
| RRF1 vs RRF60 | +.0272 [.0128, .0420] | +.0135 [.0036, .0231] | +.0019 [-.0070, .0107] |
| Stack vs RRF60 | +.0696 [.0527, .0864] | +.0384 [.0266, .0507] | +.0239 [.0147, .0334] |
| BGE vs stack | +.0082 [.0019, .0146] | +.0096 [.0048, .0148] | +.0068 [.0025, .0114] |
| Lexical vs BM25 | +.0092 [.0026, .0158] | +.0036 [-.0001, .0077] | +.0003 [-.0027, .0032] |

* **Fair comparison.** Use 50 per leg, equal weights and one-based ranks. Compute the sum of 1 / (1 + rank) for present legs. Constant 1 gave the highest macro mean in this sweep. It beat 60 on all three sets and in every scope tier. Constants 3 and 5 were close. The NFCorpus difference from 60 is uncertain.
* **Stack.** Retrieve 100 per leg, deduplicate and score all authorized union members on all three legs. Combine population z-scores with weights .50 for existing MiniLM cosine, .25 for unchanged BM25 and .25 for Granite sparse dot product. Apply zero contribution for effectively constant legs. Keep the highest 10, with ascending RowId for ties. No feedback or phrase stage. The stack gained .0298 [.0234, .0366] over fair RRF1.
* **Rerank.** Order the top 20 by .75 times normalized fusion plus .25 times normalized BGE raw logit. Use separate min-max scales over those 20 and fused order for ties. No sigmoid. The interpolation protects strong first-stage rankings.
* **Lexical only.** For the first 50 BM25 hits divide by the top BM25 score and add .30 times the fraction of distinct adjacent analyzed query pairs also adjacent in the document. Macro gain was .00436 [.00158, .00711] over BM25. Leave ordinary BM25 and both hybrid BM25 legs unchanged.

## Measurement and selection

The workspace was at `3793d4c36c901e902b6fe033b15aa5df35478f5a`. Only `dev/round2/data` supplied the three splits. FiQA has 20,000 documents and 500 queries, SciFact 5,183 and 809, NFCorpus 3,633 and 324. The harness supplies 384-dimensional all-MiniLM-L6-v2 vectors. We kept the original row order, default BM25 analyzer, k1 1.2 and b .75. The comparison baseline uses native RRF60, depths 50 and limit 10.

`common.py` loads the actual `hybrid.py` metric and layout definitions without launching its driver. nDCG uses linear relevance divided by log2(rank + 1) through rank ten and the corresponding ideal DCG. It includes every query. A private adapter copy exports rank, raw score and engine time. The offline RRF60 replay matched the native top ten. Native three-leg unions were checked against the score reconstruction at depths 20, 50 and 100. Both Rust timing implementations reproduced every stack top-ten ID, including scope. All newly generated data stayed under retrieval_stack.

Macro means weight datasets equally. Each interval uses 5,000 paired query resamples with replacement within split, seed 37934 plus split index, and the 2.5 and 97.5 percentiles. The macro bootstrap averages the three independent resampled means. Scoped intervals condition on one fixed layout. Intervals are descriptive and unadjusted for model search. The selected profiles are development estimates.

**Leave-one-dataset-out checks.** Within each family, maximize mean nDCG on the other two datasets and evaluate that choice on the omitted one. No scoped queries enter this selection. The exact folds and selected keys are in `leave_one_dataset_out`.

| Family | Omit FiQA | Omit SciFact | Omit NFCorpus | Reference |
| --- | ---: | ---: | ---: | --- |
| Equal-weight fair RRF | +.0272 | +.0115 | +.0019 | RRF60 |
| Broad fusion grid | +.0560 | +.0151 | +.0168 | RRF60 |
| Three legs, 128 and 32 term caps, depth 100 | +.0515 | +.0384 | +.0239 | RRF60 |
| Rerank given fixed stack | +.0023 | +.0096 | +.0042 | Stack |
| Lexical boost grid at 100 | +.0092 | +.0036 | -.0024 | BM25 |

The fair folds chose 1, 5 and 1. All bounded sparse folds selected Granite, two with the frozen normalization and weights. Depth 100 won all three depth checks. All reranker folds chose BGE. The lexical fold omitting NFCorpus chose a .60 boost that lost there. The smaller .30 boost won on all three measured means, but two intervals include zero. This is the weakest optional profile. The depth and rerank checks are conditional. The full selection procedure was not nested.

## Dense gap

The measured gap comes from graph search and construction. The cosine scores of returned hits agreed with independent f64 cosine rounded to the engine's f32 distance. No missed top-ten neighbor tied the returned boundary. A direct DenseHnsw build with the harness insertion order matched the adapter's first 50 IDs on every query. Its exhaustive path matched independently ordered exact cosine lists.

| Dense case | FiQA recall@10 / nDCG | SciFact | NFCorpus |
| --- | ---: | ---: | ---: |
| M16, construction 100, ef 100 | .9828 / .47484 | .9922 / .65784 | .9753 / .29684 |
| Same graph, ef 300 | .9958 / .48332 | .9991 / .66029 | .9935 / .29877 |
| M16, construction 300, ef 100 | .9860 / .47635 | .9926 / .65907 | .9765 / .29756 |
| M32, construction 100, ef 100 | .9956 / .48323 | .9980 / .65905 | .9926 / .30152 |
| Reciprocal pruning experiment, M16, 100, 100 | .9944 / .48495 | .9953 / .65905 | .9864 / .29988 |
| Exact | 1 / .48532 | 1 / .66020 | 1 / .30243 |

At ef 100, recall@50 was .9624, .9796 and .9567. The FiQA graph missed 86 of 5,000 exact top-ten slots. Widening to 300 left 21 misses, with median graph time increasing from .30 to .70 ms. Layer-zero BFS missed 12, 1 and 1 documents respectively. Even ef equal to corpus size minus one left 2, 0 and 2 top-ten slots missing, all unreachable. Setting ef to corpus size switches to exhaustive scoring. The study used `search_with_context`, avoiding the separate `try_search` floor of twice k.

The current build keeps nearest neighbors, with bridge and in-degree repairs. A controlled copy with identical search and a more selective reciprocal eviction rule recovered all three reachable sets and improved dense macro by .00479 [.00191, .00807] at ef 100. New-node diversity alone was weaker. The reciprocal variant took 7.28 s versus 5.36 s to build on FiQA. At depth 50 it moved hybrid macro from .54008 to .54000. Keep the existing graph for this stack. Investigate the dense fix independently with the structural tests in PLAN.md. Restoring reachability on three graphs gives no general guarantee.

## Sparse and fusion ablations

The permitted models used their pinned revisions in `../models/manifest.json` with role-specific encoders, fp16 service inference and maximum sequence length 512. Granite exhausted GPU memory with the service's default file batch. Its inputs were sorted by length, encoded in groups of 16, then restored to original order. The other two used encode_file. Term caps keep the largest weights, breaking ties by token ID. All isolated lists came from the engine's SparseIndex, with f64 products and sums.

| Sparse model and doc/query caps | FiQA alone | SciFact alone | NFCorpus alone | Macro fused at 100, z, 2/1/1 |
| --- | ---: | ---: | ---: | ---: |
| os_v2, all | .46137 | .72530 | .33851 | .53970 |
| os_doc_v2, all | .43975 | .71977 | .33243 | .53564 |
| granite_sparse, all | .45648 | .73921 | .30181 | .54215 |
| granite_sparse, 128/32 | .43908 | .73613 | .30346 | .54160 |
| granite_sparse, 64/16 | .40443 | .71977 | .29432 | .53688 |

Adding pruned Granite to matched dense plus BM25 gave .01416 [.00951, .01871] macro. Removing BM25 cost .02125, and removing dense cost .03812. At the same caps Granite beat os_v2 by .00492 [.00062, .00961] and os_doc_v2 by .00900 [.00446, .01364]. Capping Granite cost an estimated .00055 vs unpruned in fusion, with paired difference [-.00257, .00152]. FiQA mean terms fell from 341.5 to 127.8 per document and 68.1 to 32.0 per query. Mean postings visited fell from 355,844 to 115,140 and median isolated top-100 sparse lookup from 1.04 to .57 ms. The estimated packed postings fell from 82.0 to 30.7 MB, excluding directories and row values. SciFact and NFCorpus postings fell from 26,010 to 15,372 and 26,864 to 11,403.

| Fusion example | FiQA | SciFact | NFCorpus | Macro |
| --- | ---: | ---: | ---: | ---: |
| Equal RRF5, 50 each | .48133 | .72743 | .32548 | .51141 |
| Equal RRF10, 50 each | .47494 | .72529 | .32530 | .50851 |
| RRF1, BM25 weight .75 | .48956 | .71313 | .32238 | .50836 |
| Two legs, completed min-max, 2/1, 100 | .51563 | .73284 | .33495 | .52781 |
| Three legs, weighted RRF5 | .50994 | .72388 | .32543 | .51975 |
| Three legs, theoretical minimum and observed maximum | .48547 | .75884 | .34065 | .52832 |
| Three legs, bounded min-max | .50761 | .75983 | .34610 | .53785 |
| Three legs, observed min-max | .52020 | .75486 | .34196 | .53901 |
| Three legs, z with missing legs at cutoff | .52185 | .73986 | .32908 | .53026 |
| Three legs, completed z | .52440 | .75435 | .34606 | .54160 |

The last six rows use Granite 128/32 and 100 per leg, with dense/BM25/sparse weights 2/1/1. Filling all scores gained .01134 [.00722, .01557] over cutoff z. Completed z gained .00260 [.00076, .00446] over completed min-max and .00694 [.00300, .01101] over equal z weights. Mean union sizes were 218, 206 and 196. Macro scores at depths 10, 20, 30, 50 and 100 were .53664, .53823, .53848, .54008 and .54160. The last step added .00153 [.00011, .00302].

## Feedback and phrase tests

RM3-style feedback mixed the normalized original query with a truncated, renormalized mixture of document term distributions. Feedback document weights used softmax of BM25 divided by the mean positive feedback score. We varied 3/10 documents, 10/30 expansion terms and .20/.50 feedback weight. The best lexical mean used 10, 30 and .20. Its changes were -.0033, +.0003 and +.0139. The strongest stack variant lost .00058 [-.00286, .00156] macro.

Rocchio used the normalized query plus beta times the centroid of 3 or 10 exact neighbors, normalized again. We tested beta .25, .50 and 1 with exact first and second searches to isolate feedback. Three neighbors at .25 gained .00333 standalone but lost .00084 [-.00354, .00193] on the stack against matched exact retrieval. Omit both feedback passes.

Whole-query token phrases, literal bigrams, analyzed bigrams, ordered windows through five positions, inverse-distance IDF weighting and term coverage were tested on stored text. Literal bigrams at .30 reduced NFCorpus BM25 to .29463. Adjacent analyzed pairs gave the most useful lexical gain. Applying them after fusion added only .00171 [-.00060, .00409] macro. Use the analyzer for the lexical profile. Raw FM substring matches lack stopword removal and stemming.

## Cross-encoders

Each cell gives macro nDCG at .25 logit weight and median FiQA single-query RPC milliseconds. The service receives all documents for one query in one call.

| Model | Depth 10 | Depth 20 | Depth 30 | Depth 50 |
| --- | ---: | ---: | ---: | ---: |
| ce_minilm6 | .54400 / 7.3 | .54542 / 12.5 | .54532 / 17.9 | .54460 / 28.6 |
| ce_minilm12 | .54393 / 11.6 | .54588 / 21.1 | .54589 / 31.4 | .54524 / 50.9 |
| ce_bge_base | .54600 / 24.0 | **.54980 / 46.1** | .54972 / 69.9 | .54960 / 117.5 |

At depth 20, MiniLM6 and MiniLM12 added .00381 and .00427 macro. BGE gave .54980, .54969, .53604 and .50848 macro at weights .25, .50, .75 and 1. The .25 choice had positive incremental lower confidence bounds on each full split. BGE alone lost substantial FiQA quality. Larger prefixes cost more and failed to improve the global mean.

All queries were scored at 50. The initial sweep used prefixes of these raw logits and re-normalized within each prefix. Each smaller depth had a separate timed sample of 64 shuffled queries per split after five warmups. The frozen model and depth were then run directly on **every** query, including scoped FiQA. Those direct scores and timings supersede the prefix estimates. `score_batch_depth` distinguishes the two methods. Isolated depth-20 BGE p50/p95 milliseconds were 46.1/48.9, 47.2/50.1, 47.0/51.6 and 46.5/50.4 scoped.

## Scoped FiQA and latency

The unmodified `hybrid.py layout` with seed 0 assigned 420 distinct queries, with 120, 120, 120 and 60 in descending scope size. Real engine calls used the bitmap condition and a current-user RLS policy. Every returned candidate was checked against its owner before scoring or inference. No foreign hits were observed. The synthetic layout does not exercise column masks, concurrent revocation or historical writes.

| Scope | RRF60 | RRF1 | Stack | Stack with BGE | BM25 | Lexical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50% | .50036 | .52728 | .55749 | .55090 | .42442 | .43368 |
| 10% | .69074 | .72719 | .76147 | .76868 | .54464 | .55808 |
| 1% | .87488 | .89460 | .90484 | .90974 | .79610 | .79814 |
| 0.1% | .97760 | .97781 | .98290 | .98430 | .94510 | .94510 |

The stack gained .04585 [.03190, .06042] scoped over RRF60. Reranking gained .04762 [.03273, .06253] over RRF60 but just .00177 [-.00352, .00703] over the stack, including a 50% tier loss of .00659 [-.01715, .00312]. The scoped layout strongly favors skipping the optional pass on latency grounds. There is no scope-specific parameter change.

| Measured path, milliseconds p50 / p95 | FiQA | SciFact | NFCorpus | Scoped FiQA |
| --- | ---: | ---: | ---: | ---: |
| Native current RRF60 | 1.13 / 1.80 | .59 / .80 | .36 / .46 | 1.10 / 5.28 |
| Native RRF1 | .96 / 1.46 | .56 / .73 | .38 / .48 | .99 / 2.96 |
| Native triple retrieval, existing RRF | 1.53 / 2.06 | .88 / 1.18 | .64 / .82 | 2.03 / 3.86 |
| Rust stack, project union source values | 55.13 / 57.75 | 4.53 / 6.03 | 5.06 / 6.96 | 49.34 / 53.32 |
| Rust stack, hot lookup proxy | 2.28 / 2.94 | 1.34 / 1.87 | 1.06 / 1.60 | 2.79 / 5.52 |
| Rust lexical, hot text | 1.85 / 2.86 | 1.95 / 2.47 | 1.73 / 2.09 | 1.35 / 2.00 |
| Live sparse query plus hot stack, wall | 6.46 / 7.60 | 5.52 / 6.19 | 4.97 / 5.68 | 7.09 / 10.03 |
| Live sparse query, hot stack and BGE, wall | 48.40 / 51.08 | 49.56 / 51.45 | 49.45 / 52.22 | 49.54 / 53.37 |

**Performance dependency.** The first three rows are engine timings without inference. Triple retrieval runs the native three-leg request, RRF60 and a ten-hit projection. Its timing is a proxy for candidate cost. The Rust stack prototypes actually fetch the authorized union, complete omitted scores, normalize and sort inside the sidecar timer. One projects source cells and reanalyzes missing BM25 text. The hot version projects IDs and uses the immutable input vectors and precomputed per-document term contributions. It achieves low single-digit milliseconds. The native implementation must reuse score buffers and prove this cost again. Avoid projecting large Bytes columns for the full union. Even lexical-only projection at 50 took 20.86 ms median on FiQA. The page and cache size mismatch in PLAN.md is a plausible cause. A cache profile is needed to confirm it.

The final two rows are direct sequential wall-clock measurements, including local RPCs, per-query Granite encoding, pruning and retrieval. The live run asks for 20 hits to feed BGE and uses the harness's existing dense vectors and in-memory text. It excludes dense encoding, production document gathering and deployment overhead. It alternated the two models, so standalone percentiles should not be summed. Engine and Rust measurements used 20 warmups, live measurements ten. Some study jobs overlapped. These are warm, single-client estimates without load isolation.

**Frozen replay.** With one query per sparse call, 24/500, 34/809 and 13/324 queries changed retained term IDs relative to batch encoding. The resulting stack scores were .52437, .75434 and .34606, with .77579 scoped. BGE gave .53246, .76391 and .35262, with .77788 scoped. All mean changes were below .001. The freeze predates this replay.

## Reproduction and data dictionary

Run `./reproduce.sh` here with the supplied virtual environment, offline Cargo cache and local model service. It fixes FV_ROOT to the development harness and builds a private instrumented copy of the adapter in `study/adapter` with artifacts under `retrieval_stack/cargo_target`. It reuses cached candidate lists, inference and timings. Here `cache` links to `../scratch/heldout_study`. For a clean independent run, copy the study scripts, Rust sources and lock to a fresh sibling of study under retrieval_stack and run there with an empty cache. No database service except the supplied inference service is needed. The scripts never launch the test driver.

* `common.py`, `build.py`, `collect.py` and `native.py` prepare the three splits, instrument the adapter and collect authorized results. `graph.py`, `graph.rs` and `diversity.py` run the direct graph controls and isolated neighbor-selection experiment. `sparse.py`, `sparse.rs` and `latency.py` measure sparse lookup and single-text encoding.
* `evaluate.py`, `fusion.py`, `shortlist.py`, `costcheck.py` and `feedback.py` run the sweeps. `confirm.py` validates the chosen union against native output. `timing.py` and `timing.rs` measure both completion strategies. `rerank.py`, `verify_ce.py`, `single.py` and `online.py` measure providers and replay the fixed stack. `report.py` computes the tables, `validate.py` checks them, and `inspect_scores.py` sorts cached comparisons.
* In ablation.json, `variants` has 2,187 named entries, including controls and repeated checks. `gain` and `ci95` always compare against native RRF60. `increment` and `increment_ci95` use the listed `reference`, including plain BM25 for lexical and stack100 for CE. `paired_comparisons` contains matched component removals. `scoped_seed0` gives all tiers. Latencies include p50, p95 and sample counts where timed. Missing latency means unmeasured. `sparse_preparation` records file encoding time in ms, server time for OpenSearch and wall time for Granite.
* In keys, d/q are document/query caps, 0 means unpruned, k denotes candidate depth and trailing weights follow dense, BM25, learned order for triples. Pair is dense and BM25, dl dense and learned, bl BM25 and learned. `triple` is the equal-weight depth-50 pruning screen. `cost` compares caps at 100. `rrN` means weighted RRF constant N. `mm` uses observed extremes. `tm` uses theoretical minima (-1 for cosine, 0 otherwise) and observed maxima. `bound` also bounds maxima by 1 for cosine, summed IDF times (k1 + 1) for BM25, and the query dot the corpus coordinate maxima for sparse. `z` uses population SD. In `cut`, missing normalized contributions are zero for min-max and the leg's worst observed z for z-score. In `fill`, compute exact union scores before normalization. Empty or constant observed legs contribute zero. Rank ties use ascending row ID, except rerank ties retain fused order.
