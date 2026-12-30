import glob, gzip, json, os, csv
import numpy as np
B = os.path.join(os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), "retrieval_stack"); O = B + "/results"
sel = json.load(open(O + "/competitor_selection.json"))["selected"]
raw = {}
for f in sorted(glob.glob(B + "/round2/results/raw/hybrid/*.json.gz")):
    r = json.load(gzip.open(f))
    for x in r["res"]:
        x["seed"] = r["seed"]
        raw.setdefault((r["system"], r["ds"], r["mode"], x["leg"]), []).append(x)
def agg(rows):
    p = lambda k: [round(float(v), 3) for v in np.percentile([x[k] for x in rows if x.get(k) is not None], [50, 95])] if any(x.get(k) is not None for x in rows) else [None, None]
    a, e, pr = p("ms"), p("engine_ms"), p("provider_ms")
    return dict(n=len(rows), ndcg10=round(float(np.mean([x["ndcg"] for x in rows])), 4), recall10=round(float(np.mean([x["recall"] for x in rows])), 4),
        p50_ms=a[0], p95_ms=a[1], engine_p50_ms=e[0], engine_p95_ms=e[1], provider_p50_ms=pr[0], provider_p95_ms=pr[1],
        errors=sum(bool(x["err"]) for x in rows), foreign=sum(x["foreign"] for x in rows), under10=sum(x["n"] < 10 for x in rows))
NAME = dict(mongreldb="MongrelDB", pgvector="pgvector", lancedb="LanceDB", qdrant="Qdrant", sqlitevec="sqlite-vec")
C = ["pgvector", "lancedb", "qdrant", "sqlitevec"]
H = [("fiqa", "full", "FiQA hybrid"), ("scifact", "full", "SciFact hybrid"), ("fiqa", "scoped", "FiQA scoped hybrid")]
K = [("fiqa", "full", "FiQA keyword"), ("scifact", "full", "SciFact keyword")]
def cfgname(c):
    if c.startswith("rrf"): return f"RRF {c[3:]}"
    if c.startswith("wrrf"): a, w = c[4:].split("x"); return f"RRF {a}, dense weight {w}"
    if c.startswith("lin"): return f"linear combination, dense weight 0.{c[3:]}"
    return c.upper()
groups = {
 "A_same_pipeline_hybrid": ("hybrid", H, [("MongrelDB", "RRF 1", "mongreldb_rrf1", "mongreldb_rrf1")] + [(NAME[e], "RRF 1", e + "_rrf1", e + ("_partrrf1" if e == "sqlitevec" else "_rrf1")) for e in C]),
 "A_same_pipeline_keyword": ("sparse", K, [("MongrelDB", "BM25", "mongreldb_bm25", None)] + [(NAME[e], "native keyword", e, None) for e in C]),
 "B_full_stack_hybrid": ("hybrid", H, [("MongrelDB stack", "3-leg z-score", "mongreldb_stack", "mongreldb_stack"), ("MongrelDB stack + rerank", "3-leg z-score + BGE top 20", "mongreldb_stackrr", "mongreldb_stackrr")] + [(NAME[e], cfgname(sel[e]), e + "_best", e + "_best") for e in C]),
 "B_full_stack_keyword": ("sparse", K, [("MongrelDB", "BM25 + adjacent pairs", "mongreldb_lex", None)] + [(NAME[e], "native keyword", e, None) for e in C]),
 "ref_dense": ("dense", [("fiqa", "full", "FiQA dense"), ("scifact", "full", "SciFact dense")], [("MongrelDB", "HNSW", "mongreldb_bm25", None)] + [(NAME[e], "native", e, None) for e in C]),
 "ref_rrf60": ("hybrid", H[:2], [("MongrelDB", "RRF 60", "mongreldb_bm25", None)] + [(NAME[e], "RRF 60", e, None) for e in C]),
 "ref_learned_sparse": ("sparse", [("fiqa", "full", "FiQA learned sparse"), ("scifact", "full", "SciFact learned sparse")], [("MongrelDB", "Granite sparse only", "mongreldb_stack", None)]),
}
out, flat, md = {}, [], ["# MongrelDB retrieval stack: final test results", ""]
def boot(a, b):
    ka = {(x["seed"], x["q"]): x["ndcg"] for x in a}; kb = {(x["seed"], x["q"]): x["ndcg"] for x in b}
    ks = sorted(set(ka) & set(kb)); d = np.array([ka[k] - kb[k] for k in ks])
    rng = np.random.default_rng(37934); m = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    return dict(delta=round(float(d.mean()), 4), ci95=[round(float(v), 4) for v in np.percentile(m, [2.5, 97.5])])
paired = {}
for g, (leg, cols, rows) in groups.items():
    out[g] = []
    md += [f"## {g}", "", "| System | Config | " + " | ".join(f"{c[2]} nDCG@10 | p50/p95 ms" for c in cols) + " |", "|" + "---|" * (2 + 2 * len(cols))]
    for name, cfg, full, sc in rows:
        cells = []
        for ds, mode, lab in cols:
            s = full if mode == "full" else sc; rr = raw[(s, ds, mode, leg)]; a = agg(rr)
            rec = dict(group=g, system=name, config=cfg, harness=s, task=lab, **a)
            if mode == "scoped": rec["tiers"] = {t: agg([x for x in rr if x["tier"] == t]) for t in ["50", "10", "1", "0.1"]}
            out[g].append(rec); flat.append({k: v for k, v in rec.items() if k != "tiers"})
            cells += [f"{a['ndcg10']:.4f}", f"{a['p50_ms']:.2f}/{a['p95_ms']:.2f}"]
        md.append(f"| {name} | {cfg} | " + " | ".join(cells) + " |")
    md.append("")
    if not g.startswith("ref"):
        for ds, mode, lab in cols:
            pick = lambda r: raw[(r[2] if mode == "full" else r[3], ds, mode, leg)]
            comps = [r for r in rows if not r[0].startswith("Mongrel")]; mine = [r for r in rows if r[0].startswith("Mongrel")]
            top = max(comps, key=lambda r: np.mean([x["ndcg"] for x in pick(r)]))
            for r in mine: paired[f"{g} | {lab} | {r[0]} vs {top[0]}"] = boot(pick(r), pick(top))
for ds, mode, lab in H: paired[f"rerank gain | {lab}"] = boot(raw[("mongreldb_stackrr", ds, mode, "hybrid")], raw[("mongreldb_stack", ds, mode, "hybrid")])
tot = [x for v in raw.values() for x in v]
md += ["## Paired differences against the top competitor (bootstrap 95% CI)", ""] + [f"- {k}: {v['delta']:+.4f} {v['ci95']}" for k, v in paired.items()]
md += ["", "## MongrelDB engine and provider time (p50/p95 ms)", ""] + [f"- {r['system']} {r['task']}: engine {r['engine_p50_ms']}/{r['engine_p95_ms']}, provider {r['provider_p50_ms']}/{r['provider_p95_ms']}" for r in flat if r["provider_p50_ms"] is not None]
summ = dict(commit=os.popen(f"git -C {B}/src rev-parse HEAD").read().strip(), queries=len(tot), errors=sum(bool(x["err"]) for x in tot), foreign=sum(x["foreign"] for x in tot), competitor_selection=sel, groups=out, paired=paired)
md += ["", f"Total queries {summ['queries']}, errors {summ['errors']}, out-of-scope hits {summ['foreign']}."]
json.dump(summ, open(O + "/summary.json", "w"), indent=1)
w = csv.DictWriter(open(O + "/summary.csv", "w"), fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
open(O + "/RESULTS.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
