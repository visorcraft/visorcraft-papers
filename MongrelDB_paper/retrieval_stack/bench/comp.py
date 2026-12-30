"""Competitor native fusion configurations on top of the round 2 harness.
usage: comp.py tune ENGINE DATASET | comp.py run ENGINE CONFIG DATASET SEED MODE | comp.py check"""
import sys, os, json, time, gzip, math
import numpy as np
B = __import__("os").path.join(__import__("os").environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), "retrieval_stack")
CODE = os.environ.get("COMP_CODE", B + "/round2/code")
sys.path.insert(0, CODE)
import sys2
from sys2 import make, corpus, R2, CK, EFS
src = open(CODE + "/hybrid.py").read()
ns = {"__file__": CODE + "/hybrid.py"}
exec(src[:src.index("system, ds, seed, mode =")], ns)
layout, metrics = ns["layout"], ns["metrics"]
RRF = [f"rrf{c}" for c in (1, 3, 5, 10, 20, 60)]
EXTRA = {"qdrant": ["dbsf", "wrrf1x2", "wrrf1x3", "wrrf10x2", "wrrf10x3", "wrrf1x5", "wrrf1x8", "wrrf3x3"], "lancedb": ["lin50", "lin70", "lin90", "lin30", "lin40", "lin60"]}

def qfusion(m, cfg):
    if cfg == "dbsf": return m.FusionQuery(fusion=m.Fusion.DBSF)
    if cfg.startswith("wrrf"):
        c, w = cfg[4:].split("x"); return m.RrfQuery(rrf=m.Rrf(k=int(c) + 1, weights=[float(w), 1.0]))
    return m.RrfQuery(rrf=m.Rrf(k=int(cfg[3:]) + 1))

def search(S, eng, cfg, acl, vec, k=10):
    if cfg.startswith("rrf"):
        S.cfg["rrf"] = int(cfg[3:]); return S.search(acl, vec, k, "hybrid")
    if eng == "qdrant":
        m = S.m
        f = m.Filter(must=[m.FieldCondition(key="acl", match=m.MatchValue(value=acl))]) if acl else None
        r = S.conn().query_points(S.name, prefetch=[m.Prefetch(query=S.V[vec].tolist(), using="d", filter=f, params=m.SearchParams(hnsw_ef=EFS), limit=CK),
            m.Prefetch(query=S.sv(vec), using="s", filter=f, limit=CK)], query=qfusion(m, cfg), limit=k, with_payload=True).points
        return [[p.id, p.payload["ver"], p.payload["acl"], "ds"] for p in r]
    if eng == "lancedb":
        from lancedb.rerankers import LinearCombinationReranker
        q = S.conn().search(query_type="hybrid", vector_column_name="emb", fts_columns="body").vector(S.V[vec]).text(S.lq(vec)).distance_type("cosine").rerank(LinearCombinationReranker(weight=int(cfg[3:]) / 100, return_score="all"))
        if acl: q = q.where(f"acl = '{acl}'", prefilter=True)
        return [[x["id"], x["ver"], x["acl"], "ds"] for x in q.select(["id", "ver", "acl"]).limit(CK).to_arrow().to_pylist()[:k]]
    raise ValueError(cfg)

cmd = sys.argv[1]
if cmd == "check":
    # Verify RRF rank base: a single-leg query must score 1/(N+1) for the first hit.
    out = {}
    S = make("qdrant_rrf1", "nfcorpusdev", "chk", (), True)
    try:
        S.load([(d, 0, d, "all") for d in range(2000)]); m = S.m
        r = S.conn().query_points(S.name, prefetch=[m.Prefetch(query=S.V[0].tolist(), using="d", limit=10)], query=m.RrfQuery(rrf=m.Rrf(k=2)), limit=3).points
        out["qdrant_k2_scores"] = [p.score for p in r]
    finally: S.close()
    import pyarrow as pa
    from lancedb.rerankers import RRFReranker
    t = pa.table({"_rowid": pa.array([1, 2, 3], pa.uint64()), "_distance": pa.array([.1, .2, .3], pa.float32())})
    e = pa.table({"_rowid": pa.array([], pa.uint64()), "_score": pa.array([], pa.float32())})
    out["lancedb_K1_scores"] = RRFReranker(K=1).rerank_hybrid("q", t, e)["_relevance_score"].to_pylist()
    out["expected_N1"] = [1 / (1 + i) for i in (1, 2, 3)]
    print(json.dumps(out)); json.dump(out, open(B + "/bench/rrf_check.json", "w"), indent=1)
elif cmd == "tune":
    eng, ds = sys.argv[2], sys.argv[3]
    assert ds.endswith("dev")
    fn = f"{B}/bench/tune/{eng}_{ds}.json"
    if os.path.exists(fn): sys.exit()
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    D = corpus(ds); n = D["n"]; S = make(eng + "_rrf1", ds, "tune", (), True)
    res = {}
    try:
        S.load([(d, 0, d, "all") for d in range(n)])
        cfgs = RRF + EXTRA.get(eng, [])
        if eng == "sqlitevec":
            legs = [(S.search(None, 2*n+q, CK, "dense"), S.search(None, 2*n+q, CK, "sparse")) for q in range(len(D["qrels"]))]
            for c in cfgs:
                res[c] = float(np.mean([metrics([x[0] for x in sys2.rrf_merge([tuple(h[:3]) for h in d], [tuple(h[:3]) for h in s], 10, int(c[3:]))], D["qrels"][q])[0] for q, (d, s) in enumerate(legs)]))
        else:
            for c in cfgs:
                res[c] = float(np.mean([metrics([x[0] for x in search(S, eng, c, None, 2*n+q)], D["qrels"][q])[0] for q in range(len(D["qrels"]))]))
                print(eng, ds, c, round(res[c], 4), flush=True)
    finally: S.close()
    json.dump(res, open(fn, "w"), indent=1); print(eng, ds, res, flush=True)
elif cmd == "run":
    eng, cfg, ds, seed, mode = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
    name = f"{eng}_best"; fn = f"{R2}/results/raw/hybrid/{name}_{ds}_{mode}_s{seed}.json.gz"; os.makedirs(os.path.dirname(fn), exist_ok=True)
    if os.path.exists(fn): sys.exit()
    D = corpus(ds); n = D["n"]
    if mode == "scoped": own, ev = layout(D, seed)
    else: own, ev = {d: "all" for d in range(n)}, [(q, None, "100") for q in range(len(D["qrels"]))]
    users = sorted({a for _, a, _ in ev if a})
    S = make(eng + ("_partrrf1" if eng == "sqlitevec" and mode == "scoped" else "_rrf1"), ds, "h", users, True, rls=mode == "scoped")
    out = []
    try:
        t = time.time(); S.load([(d, 0, d, own[d]) for d in range(n)]); load = time.time() - t
        for q, a, _ in ev[:20]: search(S, eng, cfg, a, 2*n+q)
        for q, a, tier in ev:
            t = time.perf_counter(); err = None
            try: h = search(S, eng, cfg, a, 2*n+q)
            except Exception as e: h, err = [], repr(e)[:200]
            ms = (time.perf_counter() - t) * 1e3
            nd, rc = metrics([x[0] for x in h], D["qrels"][q])
            out.append(dict(q=q, acl=a, tier=tier, leg="hybrid", ms=ms, engine_ms=None, ndcg=nd, recall=rc, n=len(h), foreign=sum(a is not None and x[2] != a for x in h), err=err, ids=[x[0] for x in h]))
        json.dump(dict(system=name, config=cfg, ds=ds, seed=seed, mode=mode, load_s=load, res=out), gzip.open(fn, "wt"))
        print(name, cfg, ds, mode, seed, "err", sum(o["err"] is not None for o in out), "ndcg %.4f p50 %.2f" % (np.mean([o["ndcg"] for o in out]), np.median([o["ms"] for o in out])), flush=True)
    finally: S.close()

