import json, os
B = os.path.join(os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))), "retrieval_stack")
S = ["fiqadev", "scifactdev", "nfcorpusdev"]
out = {"rule": "Per competitor, the native fusion configuration with the highest macro-average nDCG@10 over FiQA dev, SciFact train and NFCorpus dev. Depth 50 per leg. Frozen before test runs.", "selected": {}, "sweep": {}}
for e in ["pgvector", "lancedb", "qdrant", "sqlitevec"]:
    r = {s: json.load(open(f"{B}/bench/tune/{e}_{s}.json")) for s in S}
    mac = {c: sum(r[s][c] for s in S) / 3 for c in r[S[0]]}
    best = max(mac, key=mac.get)
    out["selected"][e] = best; out["sweep"][e] = {"macro": mac, **r}
    print(e, best, {c: round(v, 4) for c, v in mac.items()})
json.dump(out, open(f"{B}/results/competitor_selection.json", "w"), indent=1)
