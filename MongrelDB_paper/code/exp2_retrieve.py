"""Experiment 2, stage 1: retrieve context for every question through one system.
usage: python code/exp2_retrieve.py SYSTEM"""
import sys, os, json, threading
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from systems import CLS, ROOT
K = 5
D = json.load(open(f"{ROOT}/data/exp2.json"))
# one commit log: acked commits 1..20, then concurrent commits 21..40
NC = D["meta"]["commits_per_regime"]
log = D["ops"]["acked"] + D["ops"]["concurrent"]
base = [tuple(r) for r in D["base"]]
log = [tuple([tuple(r) for r in x] if i < 2 else list(x) for i, x in enumerate(c)) for c in log]

class OracleSys:
    def __init__(self):
        self.V = np.fromfile(f"{ROOT}/data/exp2.f32", dtype=np.float32).reshape(-1, 384); self.st = {}
    def load(self, rows): self.st = {r[0]: r for r in rows}
    def write(self, ins, upd, dels):
        for r in list(ins) + list(upd): self.st[r[0]] = r
        for d in dels: del self.st[d]
    def search(self, acl, vec, k):
        E = [r for r in self.st.values() if r[3] == acl]
        s = self.V[[r[2] for r in E]] @ self.V[vec]
        o = np.argsort(-s, kind="stable")[:k]
        return [[E[i][0], E[i][1], float(1 - s[i]), acl] for i in o], {}
    def close(self): pass

name = sys.argv[1]
os.makedirs(f"{ROOT}/results/raw/exp2", exist_ok=True)
fn = f"{ROOT}/results/raw/exp2/retrieval_{name}.json"
if os.path.exists(fn): sys.exit()
S = OracleSys() if name == "oracle" else CLS[name]("e2" + name, f"{ROOT}/data/exp2.f32", D["users"])
out = []
try:
    S.load(base)
    for i, q in enumerate(D["qs"]): q["qid"] = i
    ex = ThreadPoolExecutor(4)
    # acked regime: each question is asked right after its commit has been acknowledged
    byc = {}
    for q in D["qs"]: byc.setdefault((q["regime"], q["c"]), []).append(q)
    for c in range(1, NC + 1):
        S.write(*log[c - 1])
        qs = byc.get(("acked", c), [])
        for q, (h, _) in zip(qs, ex.map(lambda q: S.search(q["acl"], q["vec"], K), qs)):
            out.append(dict(qid=q["qid"], rep=0, lo=c, hi=c, hits=h))
    if name != "oracle":
        # concurrent regime: for each commit, every related question is issued three times:
        # reps 0 and 1 are queued as the writer starts, rep 2 right after the commit is acknowledged
        lk = threading.Lock(); ctr = [NC, NC]
        def ask(q, rep):
            with lk: lo = ctr[0]
            h, _ = S.search(q["acl"], q["vec"], K)
            with lk: hi = ctr[1]
            return dict(qid=q["qid"], rep=rep, lo=lo, hi=hi, hits=h)
        for c in range(1, NC + 1):
            qs = byc[("concurrent", c)]
            futs = [ex.submit(ask, q, 0) for q in qs] + [ex.submit(ask, q, 1) for q in qs]
            with lk: ctr[1] = NC + c
            S.write(*log[NC + c - 1])
            with lk: ctr[0] = NC + c
            futs += [ex.submit(ask, q, 2) for q in qs]
            out += [f.result() for f in futs]
    ex.shutdown()
    json.dump(out, open(fn, "w")); print(name, len(out))
finally: S.close()

