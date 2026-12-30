import json,gzip,glob,numpy as np,os
import os as _os
_BR = _os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
V = _os.path.join(_BR, "fixes_verify_pass2"); O = _os.path.join(_BR, "round2/results/raw/hybrid")
L=lambda f: json.load(gzip.open(f,"rt"))
c=L(V+"/round2/results/raw/churn_fixed/mongreldb_s1.json.gz")["res"]
print({k:v for k,v in c[0].items()})
out={}
def get(f,leg): return {r["q"]:r["ndcg"] for r in L(f)["res"] if r["leg"]==leg}
for leg in ["sparse","hybrid","dense"]:
  m=get(V+"/round2/results/raw/hybrid/mongreldb_bm25_fiqa_full_s0.json.gz",leg)
  for y in ["sqlitevec","lancedb"]:
    o=get(f"{O}/{y}_fiqa_full_s0.json.gz",leg); d=np.array([m[q]-o[q] for q in m])
    out[f"{leg}_vs_{y}"]=dict(diff=round(float(d.mean()),4),ci95=round(float(1.96*d.std(ddof=1)/np.sqrt(len(d))),4))
w=[]
for f in glob.glob(V+"/results/raw/exp1/mongreldb_high_*.json.gz"): w+= [x["ms"] for x in L(f)["writes"]]
out["high_commits"]=dict(n=len(w),max=max(w),over1s=sum(x>1000 for x in w))
print(json.dumps(out)); json.dump(out,open(V+"/results/checks.json","w"),indent=1)
