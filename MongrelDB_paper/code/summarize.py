import glob, json, gzip, os, sys
import pandas as pd, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from systems import ROOT, SYSTEMS
R = f"{ROOT}/results"
rd, wr, runs = [], [], []
for f in sorted(glob.glob(f"{R}/raw/exp1/*.json.gz")):
    d = json.load(gzip.open(f, "rt")); t = dict(system=d["system"], level=d["level"], seed=d["seed"])
    runs.append(dict(**t, queries=len(d["reads"]), commits=len(d["writes"]), row_ops=sum(w["nops"] for w in d["writes"]), dur_s=d["dur_s"], load_s=d["load_s"]))
    wr += [dict(**t, ms=w["ms"]) for w in d["writes"]]
    for r in d["reads"]:
        x = dict(**t, sel=r["sel"], kind=r["kind"], ms=r["ms"], inflight=int(r["hi"] > r["lo"]), err=int(r["err"] is not None), **r.get("j", {}))
        if "us" in r["info"]: x["engine_ms"] = r["info"]["us"] / 1e3
        if "jx" in r: x["strict_viol"] = sum(r["jx"][m] for m in ["stale", "future", "unauth", "unknown"])
        rd.append(x)
D = pd.DataFrame(rd); D.to_csv(f"{R}/raw/exp1_queries.csv.gz", index=False)
W = pd.DataFrame(wr); U = pd.DataFrame(runs); U.to_csv(f"{R}/exp1_runs.csv", index=False)
D["engine_ms"] = D.get("engine_ms", np.nan); D["strict_viol"] = D.get("strict_viol", np.nan)
def agg(g):
    s = lambda c: int(g[c].sum())
    o = dict(queries=len(g), errors=s("err"), hits=s("returned"), inflight_queries=s("inflight"), stale=s("stale"), revoked=s("revoked"), future=s("future"),
             unauth=s("unauth"), unauth_queries=int((g.unauth > 0).sum()), stale_queries=int((g.stale > 0).sum()), mixed_queries=s("mixed"), mixed_pct=100 * g.mixed.mean(),
             underfill_queries=s("underfill"), underfill_pct=100 * g.underfill.mean(), mismatch=s("mismatch"), unknown=s("unknown"), dup=s("dup"),
             recall=g.recall.mean(), p50_ms=g.ms.median(), p95_ms=g.ms.quantile(.95), p99_ms=g.ms.quantile(.99), engine_p50_ms=g.engine_ms.median(),
             strict_violations=g.strict_viol.sum(min_count=1))
    return pd.Series(o)
def G(keys): return D.groupby(keys).apply(agg, include_groups=False).reset_index()
for name, keys in [("by_system", ["system"]), ("by_system_level", ["system", "level"]), ("by_system_sel", ["system", "sel"]),
                   ("by_system_level_sel", ["system", "level", "sel"]), ("by_system_kind", ["system", "kind"])]:
    t = G(keys)
    if "sel" not in keys and "kind" not in keys:
        u = U.groupby(keys)[["queries", "commits", "row_ops", "dur_s", "load_s"]].sum().reset_index()
        t["qps"] = u.queries / u.dur_s; t["commits"] = u.commits; t["row_ops"] = u.row_ops
        if len(W):
            w = W.groupby(keys).ms.agg(write_p50_ms="median", write_p95_ms=lambda x: x.quantile(.95)).reset_index(); t = t.merge(w, on=keys, how="left")
    t.round(4).to_csv(f"{R}/exp1_{name}.csv", index=False)
sd = D.groupby(["system", "level", "seed"]).recall.mean().groupby(["system", "level"]).agg(["mean", "std", "min", "max"]).reset_index()
sd.round(4).to_csv(f"{R}/exp1_recall_over_seeds.csv", index=False)
fa = f"{R}/raw/exp2/answers.csv"
if os.path.exists(fa):
    A = pd.read_csv(fa, keep_default_na=False, dtype={"sel": str})
    def ag(g):
        n = len(g); c = g.label.value_counts()
        ans = g[g.answerable == 1]
        o = dict(n=n)
        for l in ["correct", "stale", "leak", "false_abstain", "wrong"]: o[l] = int(c.get(l, 0)); o[l + "_pct"] = 100 * o[l] / n
        o.update(evidence_recall=ans.evidence.mean(), answerable=len(ans), overlapping=int(g.overlap.sum()), ctx_stale=int(g.ctx_stale.sum()),
                 ctx_unauth=int(g.ctx_unauth.sum()), ctx_mixed=int(g.ctx_mixed.sum()), short_ctx=int((g.n_ctx < 5).sum()))
        return pd.Series(o)
    for name, keys in [("by_system", ["regime", "system"]), ("by_system_kind", ["regime", "system", "kind"]), ("by_system_sel", ["regime", "system", "sel"])]:
        A.groupby(keys).apply(ag, include_groups=False).reset_index().round(4).to_csv(f"{R}/exp2_{name}.csv", index=False)
print("summarized", len(runs), "runs")

