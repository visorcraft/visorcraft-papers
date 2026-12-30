"""Prepare BEIR FiQA and SciFact: dense embeddings and shared BM25 sparse terms."""
import os, sys, json, re, math, zlib, hashlib, pickle, collections
import numpy as np
R = os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))); D = R + "/round2/data"
sys.path.insert(0, R + "/code")
from embed import embed
import random
STOP = set("a an and are as at be but by for from has have he i if in into is it its of on or that the their them they this to was were will with you your we what which who how do does can not no so my me".split())
def tok(t): return [w for w in re.findall(r"[a-z0-9_]+", t.lower()) if w not in STOP]
tid = lambda w: zlib.crc32(w.encode())
def load(name, nmax=None):
    docs = {}
    for l in open(f"{D}/{name}/corpus.jsonl"):
        j = json.loads(l); t = (j.get("title", "") + " " + j["text"]).strip()
        if len(j["text"].strip()) > 20: docs[j["_id"]] = t
    qs = {j["_id"]: j["text"] for j in map(json.loads, open(f"{D}/{name}/queries.jsonl"))}
    qrels = collections.defaultdict(dict)
    for l in list(open(f"{D}/{name}/qrels/test.tsv"))[1:]:
        q, d, s = l.split()
        if d in docs and int(s) > 0: qrels[q][d] = int(s)
    keys = list(docs)
    if nmax:
        rel = {d for r in qrels.values() for d in r}
        rest = [d for d in keys if d not in rel]; random.Random(0).shuffle(rest)
        keep = rel | set(rest[:nmax - len(rel)]); keys = [d for d in keys if d in keep]
    ix = {d: i for i, d in enumerate(keys)}
    qk = sorted(qrels)
    qt = [qs[q] for q in qk]
    # content revision for churn: drop the first sentence-ish fifth of the text
    texts = [docs[d] for d in keys]
    rev = [t[len(t) // 5:] for t in texts]
    alltxt = texts + rev + qt
    V = embed(alltxt)
    # BM25_START
    T = [collections.Counter(tok(t)) for t in alltxt]
    N = len(texts); L = [sum(c.values()) for c in T]; avg = sum(L[:N]) / N
    df = collections.Counter(w for c in T[:N] for w in c)
    idf = lambda w: math.log(1 + (N - df[w] + .5) / (df[w] + .5))
    def dvec(i):
        norm = 1.2 * (.25 + .75 * L[i] / avg)
        return {tid(w): tf * 2.2 / (tf + norm) for w, tf in T[i].items()}
    def qvec(i): return {tid(w): idf(w) for w in T[i]}
    # BM25_END
    S = [dvec(i) for i in range(2 * N)] + [qvec(i) for i in range(2 * N, len(alltxt))]
    V.tofile(f"{D}/{name}.f32")
    with open(f"{D}/{name}.sparse", "wb") as f:
        for s in S:
            it = sorted(s.items()); f.write(np.array([len(it)], np.uint32).tobytes())
            f.write(np.array(it, dtype=[("t", "<u4"), ("w", "<f4")]).tobytes())
    json.dump(alltxt, open(f"{D}/{name}.txt.json", "w"))
    pickle.dump(dict(n=N, texts=alltxt, sparse=S, toks=[list(c) for c in T[2 * N:]], qrels=[{ix[d]: g for d, g in qrels[q].items()} for q in qk], qids=qk), open(f"{D}/{name}.pkl", "wb"))
    return dict(source=f"BEIR {name}", zip_sha256=hashlib.sha256(open(f"{D}/{name}.zip", "rb").read()).hexdigest(), docs=N, queries=len(qk))
meta = [load("scifact"), load("fiqa", 20000)]
json.dump(meta, open(f"{D}/meta.json", "w"), indent=1); print(meta)

