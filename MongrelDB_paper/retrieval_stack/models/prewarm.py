import json, os, pickle, sys, time
_RS = os.path.join(os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))), "retrieval_stack")
sys.path.insert(0, os.path.join(_RS, "models"))
from mclient import MC
c = MC()
for d, n in [("dev/round2/data","fiqadev"),("dev/round2/data","scifactdev"),("dev/round2/data","nfcorpusdev"),("round2/data","fiqa"),("round2/data","scifact")]:
    T = json.load(open(f"{_RS}/{d}/{n}.txt.json")); N = pickle.load(open(f"{_RS}/{d}/{n}.pkl","rb"))["n"]; t=time.time()
    for i in range(0, N, 4000): c(op="sparse", model="granite_sparse", mode="doc", cached=True, texts=T[i:min(N,i+4000)])
    print(n, N, round(time.time()-t,1), flush=True)
print("PREWARM_DONE")
