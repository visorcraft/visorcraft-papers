"""Aggregate raw results into results/summary.json."""
import glob, gzip, json, os, re, collections, subprocess, importlib.metadata as md
import numpy as np
R2 = __import__("os").environ.get("FV_ROOT", __import__("os").path.join(__import__("os").environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))), "fixes_verify_pass2")) + "/round2"
def raw(t):
    g = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{R2}/results/raw/{t}/*.gz")):
        d = json.load(gzip.open(f)); g[d.get("system", d.get("mode"))].append(d)
    return g
P = lambda x, p=50: round(float(np.percentile(x, p)), 3); M = lambda x: round(float(np.mean(x)), 4)
S = {}
h = raw("hybrid"); S["hybrid_scoped"] = {}; S["hybrid_full"] = {}
for s, runs in h.items():
    sc = [r for d in runs if d["mode"] == "scoped" for r in d["res"]]
    if sc:
        S["hybrid_scoped"][s] = {}
        for t in ["50", "10", "1", "0.1", "all"]:
            g = [r for r in sc if t == "all" or r["tier"] == t]
            S["hybrid_scoped"][s][t] = dict(n=len(g), ndcg=M([r["ndcg"] for r in g]), recall=M([r["recall"] for r in g]), p50=P([r["ms"] for r in g]), p95=P([r["ms"] for r in g], 95),
                foreign=sum(r["foreign"] for r in g), errors=sum(r["err"] is not None for r in g), short=sum(r["n"] < 10 for r in g))
            if g[0]["engine_ms"] is not None: S["hybrid_scoped"][s][t]["engine_p50"] = P([r["engine_ms"] for r in g])
    for d in runs:
        if d["mode"] == "full":
            for leg in ["dense", "sparse", "hybrid"]:
                g = [r for r in d["res"] if r["leg"] == leg]
                S["hybrid_full"].setdefault(d["ds"], {}).setdefault(s, {})[leg] = dict(ndcg=M([r["ndcg"] for r in g]), recall=M([r["recall"] for r in g]), p50=P([r["ms"] for r in g]), p95=P([r["ms"] for r in g], 95), errors=sum(r["err"] is not None for r in g))
S["churn"] = {}
for s, runs in raw("churn").items():
    g = [r for d in runs for r in d["res"]]; w = [x for d in runs for x in d["write_ms"]]; mix = sum(len(r["vers"]) > 1 for r in g)
    S["churn"][s] = dict(seeds=len(runs), reads=len(g), writes=len(w), mixed=mix, mixed_pct=round(100 * mix / len(g), 3), mixed_per_seed=[sum(len(r["vers"]) > 1 for r in d["res"]) for d in runs],
        cross_leg=None if s == "qdrant" else sum(r["cross"] for r in g), dup_doc=sum(r["dup"] > 0 for r in g), foreign=sum(r["foreign"] for r in g), short=sum(r["n"] < 10 for r in g),
        errors=sum(d["nerr"] for d in runs), p50=P([r["ms"] for r in g]), p95=P([r["ms"] for r in g], 95), write_p50=P(w), write_max=max(w), reads_per_s=round(len(g) / sum(d["dur"] for d in runs)))
S["churn_fixed"] = {}
for s, runs in raw("churn_fixed").items():
    g = [r for d in runs for r in d["res"]]; w = [x for d in runs for x in d["write_ms"]]; mix = sum(len(r["vers"]) > 1 for r in g)
    S["churn_fixed"][s] = dict(seeds=len(runs), reads=len(g), writes=len(w), mixed=mix, mixed_pct=round(100 * mix / len(g), 3), mixed_per_seed=[sum(len(r["vers"]) > 1 for r in d["res"]) for d in runs],
        cross_leg=None if s == "qdrant" else sum(r["cross"] for r in g), dup_doc=sum(r["dup"] > 0 for r in g), foreign=sum(r["foreign"] for r in g), short=sum(r["n"] < 10 for r in g),
        errors=sum(d["nerr"] for d in runs), p50=P([r["ms"] for r in g]), p95=P([r["ms"] for r in g], 95), write_p50=P(w), write_max=max(w), reads_per_s=round(len(g) / sum(d["dur"] for d in runs)))
S["timetravel"] = {}
for s, runs in raw("timetravel").items():
    g = [r for d in runs for r in d["res"]]
    S["timetravel"][s] = dict(seeds=len(runs), n=len(g), wrong_rows=sum(r["wrong"] for r in g), bad_queries=sum(r["wrong"] > 0 for r in g), exact=M([r["exact"] for r in g]), recall=M([r["recall"] for r in g]),
        p50=P([r["ms"] for r in g]), p95=P([r["ms"] for r in g], 95), mb=round(np.mean([d["size"] for d in runs]) / 1e6, 1), write_p50=P([x for d in runs for x in d["write_ms"]]), after_compaction=[d["extra"] for d in runs if d["extra"]])
S["underfill"] = {}
for s, runs in raw("underfill").items():
    g = [r for d in runs for r in d["res"]]; o = {}
    for c in dict.fromkeys(r["case"] for r in g):
        x = [r for r in g if r["case"] == c]
        o[c] = dict(n=len(x), mean_rows=M([r["n"] for r in x]), recall=M([r["recall"] for r in x]), unexpected_short=sum(r["n"] < r["expected"] for r in x), reasons=dict(collections.Counter(str(r["reason"]) for r in x)))
    o["_short_total"] = sum(r["n"] < 20 for r in g); o["_explained"] = sum(r["n"] < 20 and r["reason"] is not None for r in g); o["_n"] = len(g); o["_unexpected_short"] = sum(r["n"] < r["expected"] for r in g)
    S["underfill"][s] = o
S["identity"] = {}
for s, runs in raw("identity").items():
    o = collections.defaultdict(list)
    for d in runs:
        for c in d["cases"]: o[c["mode"] + "/" + c["case"]].append(c)
    S["identity"][s] = {k: dict(trials=len(v), rejected=sum(c["err"] is not None for c in v), ndcg=M([c["ndcg"] for c in v if c.get("ndcg") is not None]) if any(c.get("ndcg") is not None for c in v) else None,
        example=(v[0]["err"] or v[0].get("provenance") or "")[:200].replace("\n", " ")) for k, v in o.items()}
S["encryption"] = {}
for s, runs in raw("enc").items():
    S["encryption"][s] = dict(seeds=len(runs), load_s=M([d["load_s"] for d in runs]), p50={a: P([x for d in runs for x in d["lat"][a]]) for a in runs[0]["lat"]}, write_p50=P([x for d in runs for x in d["write_ms"]]),
        open_ms=M([d["open_ms"] for d in runs]), same_after_reopen=sum(d["same"] for d in runs), mb=round(np.mean([d["size"] for d in runs]) / 1e6, 1), scan=[d["scan"] for d in runs], rejected=[d["rejected"] for d in runs])
def glue(f):
    c = collections.Counter(); cur = None
    for l in open(f"{R2}/code/{f}"):
        m = re.search(r"GLUE_START (\w+)", l)
        if m: cur = m.group(1); continue
        if "GLUE_END" in l: cur = None; continue
        if cur and l.strip(): c[cur] += 1
    return dict(c)
S["glue_lines"] = {f: glue(f + ".py") for f in ("timetravel", "identity")}
v = {p: md.version(p) for p in ("lancedb", "sqlite-vec", "qdrant-client", "psycopg", "pgvector", "sentence-transformers", "numpy")}
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
old = json.load(open(__import__("os").path.join(__import__("os").environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))), "round2/results/summary.json")))["config"]["versions"]
v.update(mongreldb="0.71.0 perf-retrieval-contract-fixes 3793d4c36c901e902b6fe033b15aa5df35478f5a", rustc=sh("rustc -V"), sqlite=__import__("sqlite3").sqlite_version,
         postgres=old["postgres"], qdrant=old["qdrant"])
S["config"] = dict(versions=v, data=json.load(open(R2 + "/data/meta.json")), hnsw=dict(m=16, ef_construction=100, ef_search=100), rrf=dict(k=60, candidates_per_leg=50), seeds=[1, 2, 3], identity_seeds=[0, 1, 2],
    embedding="all-MiniLM-L6-v2 rev 1110a243fdf4706b3f48f1d95db1a4f5529b4d41", embedding_alt="all-MiniLM-L12-v2", hardware="Intel Core Ultra 9 386H 16 threads, 62 GB RAM, 8 CPUs per container")
json.dump(S, open(R2 + "/results/summary.json", "w"), indent=1, default=float)
print(json.dumps(S, default=float))

