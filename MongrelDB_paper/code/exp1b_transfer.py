"""Supplementary probe for Experiment 1. Each write hands one row to a new owner and replaces its content atomically in that
same single-row write. Four readers query as the old owner while it happens. A hit that carries the new owner's content
version exposes content the caller was never allowed to see."""
import sys, os, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from systems import CLS, ROOT, SYSTEMS
N, B, K = 10000, 200, 5
out = {}
for name in SYSTEMS:
    S = CLS[name]("e1b" + name, f"{ROOT}/data/exp1.f32", ["alice", "bob"])
    try:
        S.load([(i, 0, i * 4, "alice" if i < 2000 else "bob", "doc") for i in range(N)])
        ex = ThreadPoolExecutor(4); ev = []; total = [0]
        def ask(d):
            h, _ = S.search("alice", d * 4, K)
            total[0] += 1
            ev.extend(dict(q=d, hit=x) for x in h if x[1] != 0)
        for d in range(B):
            f = [ex.submit(ask, d) for _ in range(3)]
            S.write([], [(d, 1, d * 4 + 1, "bob", "doc")], [])
            f.append(ex.submit(ask, d))
            for x in f: x.result()
        ex.shutdown(); out[name] = dict(transfers=B, queries=total[0], leaked_new_content=len(ev), examples=ev[:20]); print(name, total[0], len(ev), flush=True)
    finally: S.close()
json.dump(out, open(f"{ROOT}/results/exp1b_transfer.json", "w"), indent=1)

