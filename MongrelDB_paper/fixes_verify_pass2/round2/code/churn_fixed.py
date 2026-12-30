"""Equal-commit variant of churn.py: runs until NC commits (3rd arg), then stops. usage: churn_fixed.py SYSTEM SEED COMMITS"""
"""T1b: cross-leg snapshot consistency of hybrid retrieval under churn. usage: churn.py SYSTEM SEED [seconds]
Each commit rewrites all 40 rows of one scope atomically, stamps ver=commit, and shifts content by one position.
A result whose hits carry more than one ver mixes snapshots."""
import sys, os, json, time, random, gzip, threading
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sys2 import make, corpus, R2
system, seed = sys.argv[1], int(sys.argv[2]); dur = float(sys.argv[3]) if len(sys.argv) > 3 else 20
NC = int(dur)
fn = f"{R2}/results/raw/churn_fixed/{system}_s{seed}.json.gz"; os.makedirs(os.path.dirname(fn), exist_ok=True)
if os.path.exists(fn): sys.exit()
D = corpus("scifact"); n = D["n"]; G, M = 8, 40
rng = random.Random(seed); docs = rng.sample(range(n), n)
name = lambda g: f"g{g}"
rows = [(i, 0, docs[i], name(i // M) if i < G * M else "bg") for i in range(n)]
S = make(system, "scifact", "c", [name(g) for g in range(G)], True, rls=True)
stop = threading.Event(); out = [[] for _ in range(4)]; writes = []; errs = []
def reader(j):
    r = random.Random(seed * 100 + j)
    while not stop.is_set():
        g = r.randrange(G); q = docs[g * M + r.randrange(M)]
        t = time.perf_counter()
        try: h = S.search(name(g), q, 10, "hybrid")
        except Exception as e: errs.append(repr(e)[:200]); continue
        ms = (time.perf_counter() - t) * 1e3
        vs = {x[1] for x in h}; seen = {}
        for x in h: seen.setdefault(x[0], set()).add(x[1])
        dv = {x[1] for x in h if "d" in x[3]}; sv = {x[1] for x in h if "s" in x[3]}
        out[j].append(dict(g=g, ms=ms, n=len(h), vers=sorted(vs), cross=bool(dv and sv and (dv | sv) != (dv & sv)) if not system.startswith("qdrant") else None,
                           dup=sum(len(v) > 1 for v in seen.values()), foreign=sum(x[2] != name(g) for x in h)))
def writer():
    c = 0
    while c < NC:
        c += 1; g = c % G
        upd = [(g * M + i, c, docs[g * M + (i + c // G + 1) % M], name(g)) for i in range(M)]
        t = time.perf_counter()
        try: S.write([], upd, [])
        except Exception as e: errs.append("W " + repr(e)[:200]); continue
        writes.append((time.perf_counter() - t) * 1e3); time.sleep(0.005)
    stop.set()
try:
    S.load(rows)
    th = [threading.Thread(target=writer)] + [threading.Thread(target=reader, args=(j,)) for j in range(4)]
    T0 = time.time(); [t.start() for t in th]; [t.join() for t in th]; dur = time.time() - T0
    res = sum(out, [])
    json.dump(dict(system=system, seed=seed, dur=dur, write_ms=writes, errs=errs[:20], nerr=len(errs), res=res), gzip.open(fn, "wt"))
    print(system, seed, "reads", len(res), "writes", len(writes), "mixed", sum(len(o["vers"]) > 1 for o in res), "cross", sum(bool(o["cross"]) for o in res),
          "dup", sum(o["dup"] > 0 for o in res), "p50 %.2f" % np.median([o["ms"] for o in res]), "err", len(errs), errs[:1], flush=True)
finally: S.close()

