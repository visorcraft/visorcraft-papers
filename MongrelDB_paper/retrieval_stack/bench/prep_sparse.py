import os, re, math, zlib, pickle, collections
_BENCH_ROOT = os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
B = os.path.join(_BENCH_ROOT, "retrieval_stack"); O = B + "/bench/tuneroot/round2/data"
src = open(os.path.join(_BENCH_ROOT, "round2/code/prep.py")).read()
exec(src[src.index("STOP"):src.index("def load")])
for ds in ["fiqadev", "scifactdev", "nfcorpusdev"]:
    D = pickle.load(open(f"{B}/dev/round2/data/{ds}.pkl", "rb")); alltxt = D["texts"]; texts = alltxt[:D["n"]]
    exec(src[src.index("# BM25_START"):src.index("# BM25_END")].replace("\n    ", "\n"))
    D["sparse"] = [dvec(i) for i in range(2 * N)] + [qvec(i) for i in range(2 * N, len(alltxt))]
    pickle.dump(D, open(f"{O}/{ds}.pkl", "wb"))
    if not os.path.exists(f"{O}/{ds}.f32"): os.symlink(f"{B}/dev/round2/data/{ds}.f32", f"{O}/{ds}.f32")
    print(ds, "ok")
