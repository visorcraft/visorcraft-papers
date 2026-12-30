"""T1a: filtered hybrid retrieval quality on BEIR. usage: hybrid.py SYSTEM DATASET SEED [mode]
mode 'scoped' (FiQA, RLS on) or 'full' (unfiltered, seed ignored)."""
import sys, os, json, time, math, random, gzip
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sys2 import make, corpus, R2
# tier: (share, number of groups, queries per group)
TIERS = {"50": (.5, 1, 120), "10": (.1, 2, 60), "1": (.01, 10, 12), "0.1": (.001, 30, 2)}
def layout(D, seed):
    rng = random.Random(seed); n = D["n"]; qs = list(range(len(D["qrels"]))); rng.shuffle(qs)
    own, ev, fill = {}, [], {}
    # place small scopes first so contested documents do not starve them
    for t in ["0.1", "1", "10", "50"]:
        sh, g, nq = TIERS[t]
        for i in range(g):
            name = f"s{t.replace('.', 'p')}_{i}"; cnt = 0; size = int(round(sh * n)); got = 0
            while got < nq:
                q = qs.pop()
                rel = [d for d in D["qrels"][q] if own.get(d, name) == name]
                new = [d for d in rel if d not in own]
                if len(rel) < len(D["qrels"][q]) or cnt + len(new) > size // 2: continue
                for d in new: own[d] = name
                cnt += len(new); got += 1; ev.append((q, name, t))
            fill[name] = size - cnt
    rest = [d for d in range(n) if d not in own]; rng.shuffle(rest)
    for name, c in fill.items():
        for _ in range(c): own[rest.pop()] = name
    for d in rest: own[d] = "other"
    return own, sorted(ev, key=lambda e: e[1])
def metrics(ids, rel):
    g = [rel.get(i, 0) for i in ids[:10]]
    dcg = sum(x / math.log2(j + 2) for j, x in enumerate(g)); idcg = sum(x / math.log2(j + 2) for j, x in enumerate(sorted(rel.values(), reverse=True)[:10]))
    return dcg / idcg, sum(x > 0 for x in g) / len(rel)
system, ds, seed, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
fn = f"{R2}/results/raw/hybrid/{system}_{ds}_{mode}_s{seed}.json.gz"; os.makedirs(os.path.dirname(fn), exist_ok=True)
if os.path.exists(fn): sys.exit()
D = corpus(ds); n = D["n"]
if mode == "scoped": own, ev = layout(D, seed)
else: own, ev = {d: "all" for d in range(n)}, [(q, None, "100") for q in range(len(D["qrels"]))]
if len(sys.argv) > 5: ev = ev[::int(sys.argv[5])]
users = sorted({a for _, a, _ in ev if a})
S = make(system, ds, "h", users, True, rls=mode == "scoped")
out = []
try:
    t = time.time(); S.load([(d, 0, d, own[d]) for d in range(n)]); load = time.time() - t
    legs = ["hybrid"] if mode == "scoped" else ["dense", "sparse", "hybrid"]
    profile = S.cfg.get("profile")
    if profile == "lex": legs = ["sparse"]
    elif profile == "stack" and mode == "full": legs = ["sparse", "hybrid"]
    elif profile or "rrf" in S.cfg: legs = ["hybrid"]
    for q, a, _ in ev[:20]: S.search(a, 2 * n + q, leg="sparse" if profile == "lex" else "hybrid")
    for leg in legs:
        for q, a, tier in ev:
            t = time.perf_counter(); err = None
            try: h = S.search(a, 2 * n + q, 10, leg)
            except Exception as e: h, err = [], repr(e)[:200]
            ms = (time.perf_counter() - t) * 1e3
            nd, rc = metrics([x[0] for x in h], D["qrels"][q])
            eng = S.tl.last["us"] / 1e3 if system.startswith("mongrel") and not err else None
            out.append(dict(q=q, acl=a, tier=tier, leg=leg, ms=ms, engine_ms=eng, ndcg=nd, recall=rc, n=len(h), foreign=sum(a is not None and x[2] != a for x in h), err=err, ids=[x[0] for x in h]))
            if profile:
                out[-1]["provider_ms"] = S.tl.last["provider_ms"] if not err else None
                if not err: out[-1]["engine_ms"] = S.tl.last["engine_ms"]
    json.dump(dict(system=system, ds=ds, seed=seed, mode=mode, load_s=load, res=out), gzip.open(fn, "wt"))
    print(system, ds, mode, seed, "load", round(load, 1), "err", sum(o["err"] is not None for o in out), [o["err"] for o in out if o["err"]][:1])
    for key in dict.fromkeys((o["leg"], o["tier"]) for o in out):
        g = [o for o in out if (o["leg"], o["tier"]) == key]
        print("  ", *key, len(g), "ndcg %.4f p50 %.2f" % (np.mean([o["ndcg"] for o in g]), np.median([o["ms"] for o in g])), flush=True)
finally: S.close()

