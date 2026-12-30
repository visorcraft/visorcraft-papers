import sys,random,os,json,numpy as np
_FV = os.path.join(os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))), "fixes_verify_pass2")
sys.path.insert(0, os.path.join(_FV, "round2/code"))
from sys2 import make, corpus
D=corpus("scifact"); n=D["n"]; docs=random.Random(1).sample(range(n),n); G,M=8,40
S=make("mongreldb","scifact","lc",[f"g{g}" for g in range(G)],True,rls=True)
try:
  S.load([(i,0,docs[i],f"g{i//M}" if i<G*M else "bg") for i in range(n)])
  S.write([],[(i,1,docs[(i+1)%M],"g0") for i in range(M)],[])
  L=[h[3] for i in range(80) for h in S.search(f"g{i//M}",docs[i],10,"hybrid")]
  r=dict(hits=len(L),with_s=sum("s" in l for l in L),with_d=sum("d" in l for l in L),s_only=sum(l=="s" for l in L))
  print(r); json.dump(r,open(os.path.join(_FV, "results/churn_leg_check.json"),"w"))
finally: S.close()
