"""T4: short results and whether the engine explains them. usage: underfill.py SYSTEM SEED"""
import sys, os, json, time, random, gzip
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sys2 import make, corpus, R2
system, seed = sys.argv[1], int(sys.argv[2])
fn = f"{R2}/results/raw/underfill/{system}_s{seed}.json.gz"; os.makedirs(os.path.dirname(fn), exist_ok=True)
if os.path.exists(fn): sys.exit()
D = corpus("fiqa"); n = D["n"]; V = D["V"]; K = 20
base, _, var = system.partition("_")
# name: (eligible rows, adversarial?)
CASES = {"e0": (0, 0), "e5": (5, 0), "e12": (12, 0), "e200": (200, 0), "e2000": (2000, 0), "e10000": (10000, 0), "far400": (400, 1)}
rng = random.Random(seed); allq = V[2 * n:]; center = allq.mean(0); dist = np.argsort(V[:n] @ center)
far = [int(i) for i in dist[:400]]; own = {i: "far400" for i in far}
rest = [i for i in range(n) if i not in own]; rng.shuffle(rest)
for a, (c, _) in CASES.items():
    if a == "far400": continue
    for _ in range(c): own[rest.pop()] = a
S = make(base, "fiqa", f"u{seed}", [], False)
res = []
def run(a, q):
    """returns hits and the reason the engine itself gives (None if the response carries none)"""
    if base == "mongreldb":
        h = S.search(a, q, K, "dense", trace=True, **({"cap": 100} if var == "cap" else {})); t = S.tl.last["trace"]
        return [(x[0], x[1]) for x in h], t["underfill_reason"], bool(t["cap_hit"])
    if base == "pgvector":
        h = [(x[0], x[1]) for x in S.conn().execute(f"select id, ver from {S.t} where acl=%s order by emb <=> %s limit {K}", (a, V[q])).fetchall()]
    else: h = [(x[0], x[1]) for x in S.search(a, q, K, "dense")]
    return h, None, False
try:
    S.load([(i, 0, i, own.get(i, "bg")) for i in range(n)])
    if base == "pgvector" and var == "iter": S.conn().execute("set hnsw.iterative_scan = strict_order")
    if base == "pgvector":
        plan = {a: S.conn().execute(f"explain select id from {S.t} where acl=%s order by emb <=> %s limit {K}", (a, V[2 * n])).fetchall() for a in CASES}
        plan = {a: "hnsw" if "emb_idx" in str(p) else "exact" for a, p in plan.items()}
    else: plan = {}
    qs = rng.sample(range(len(allq)), 25)
    for a in CASES:
        ids = [i for i in own if own[i] == a]
        for q in qs:
            q += 2 * n; h, why, cap = run(a, q); got = [x[0] for x in h]
            top = set(np.array(ids)[np.argsort(-(V[ids] @ V[q]))[:K]].tolist()) if ids else set()
            exp = min(K, len(ids))
            res.append(dict(case=a, eligible=len(ids), expected=exp, n=len(got), reason=why, cap_hit=cap, recall=len(top & set(got)) / len(top) if top else 1.0))
    json.dump(dict(system=system, seed=seed, plan=plan, res=res), gzip.open(fn, "wt"))
    for a in CASES:
        g = [r for r in res if r["case"] == a]
        print(system, a, "n %.1f/%d rec %.3f" % (np.mean([r["n"] for r in g]), g[0]["expected"], np.mean([r["recall"] for r in g])), {str(r["reason"]) for r in g}, sum(r["cap_hit"] for r in g), plan.get(a, ""), flush=True)
finally: S.close()

