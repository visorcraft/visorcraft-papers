"""Dump every flagged result with the history of the offending rows."""
import sys, os, gzip, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import exp1
M = ["unknown", "stale", "future", "unauth", "mismatch", "dup", "mixed", "underfill", "outside"]
meta = json.load(open("data/exp1_meta.json")); nb = np.load("data/exp1_nb.npy")
V = np.fromfile("data/exp1.f32", dtype=np.float32).reshape(-1, 384)
out, cache = [], {}
for f in sorted(glob.glob("results/raw/exp1/*.json.gz")):
    d = json.load(gzip.open(f, "rt"))
    bad = [r for r in d["reads"] if any(r[k][m] for k in ("j", "jx") if k in r for m in M)]
    if not bad: continue
    ck = (d["seed"], d["commits"])
    if ck not in cache:
        base, com, _, _ = exp1.workload(d["seed"], d["n"], d["commits"], len(d["reads"]), nb, meta["query_offset"], meta["n_docs"] - d["n"])
        cache[ck] = exp1.Oracle(base, com, V)
    O = cache[ck]
    for r in bad:
        x = r.get("jx", r["j"])["at"]; det = []
        for h in r["hits"]:
            v = O.ver(h[0], h[1]); dist = 1 - float(V[v[2][2]] @ V[r["vec"]])
            if (v[0] > r["lo"] or v[1] <= r["hi"] or v[2][3] != r["acl"] or abs(dist - h[2]) > 2e-3 or h[3] != v[2][3]):
                det.append(dict(hit=h, true_dist=dist, history=O.h[h[0]]))
        out.append(dict(run=os.path.basename(f), **{k: r.get(k) for k in ("i", "acl", "sel", "kind", "vec", "lo", "hi", "j", "jx", "info")}, rows=det))
json.dump(out, open("results/exp1_anomalies.json", "w"), indent=1); print(len(out))

import pandas as pd
d = pd.read_csv("results/raw/exp1_queries.csv.gz", dtype={"sel": str})
c = d[d.level != "none"].copy(); cols = ["stale", "revoked", "future", "unauth", "mismatch", "mixed", "underfill"]
c["flagged"] = (c[cols] > 0).any(axis=1).astype(int)
c.groupby("system").agg(churn_queries=("flagged", "size"), overlapping_write=("inflight", "sum"), flagged_queries=("flagged", "sum"), **{k: (k, "sum") for k in cols}).to_csv("results/exp1_churn_violations.csv")
