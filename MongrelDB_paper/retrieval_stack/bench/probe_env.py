
import os, pickle, inspect, sys
import lancedb, lancedb.rerankers as rr, qdrant_client
from qdrant_client import models as m
from importlib.metadata import version
_BENCH_ROOT = os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
for p in ["lancedb","qdrant-client","sqlite-vec","pgvector"]: print(p, version(p))
for d in ["dev/round2/data/fiqadev","dev/round2/data/scifactdev","dev/round2/data/nfcorpusdev","round2/data/fiqa","round2/data/scifact"]:
    D=pickle.load(open(os.path.join(_BENCH_ROOT, f"retrieval_stack/{d}.pkl"),"rb"))
    print(d, list(D), D["n"], len(D["qrels"]))
print(rr.__all__ if hasattr(rr,"__all__") else dir(rr))
print(inspect.getsource(rr.RRFReranker))
print(inspect.signature(rr.LinearCombinationReranker.__init__))
print(m.Rrf.model_fields); print(list(m.Fusion))
print(inspect.getsource(m.Rrf)[:1500])

