import json,glob,os,numpy as np
V=os.path.join(os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))), "fixes_verify_pass2"); o={}
for f in sorted(glob.glob(V+"/results/asof_sql/*.json")):
    d=json.load(open(f)); r={}
    for k,L in d.items():
        ok=[x for x in L if "err" not in x]; e=[x["err"] for x in L if "err" in x]
        r[k]=dict(n=len(L),errors=len(e),err=e[0] if e else None,p50=round(float(np.median([x["ms"] for x in L])),2))
        if ok: r[k].update(wrong=sum(x["wrong"] for x in ok),missing=sum(x["missing"] for x in ok),exact=sum(x["exact"] for x in ok),recall=round(float(np.mean([x["recall"] for x in ok])),3),rows=round(float(np.mean([x["n"] for x in ok])),1))
        print(os.path.basename(f),k,r[k])
    o[os.path.basename(f)[:-5]]=r
json.dump(o,open(V+"/results/asof_sql_summary.json","w"),indent=1)