"""T6: MongrelDB at-rest encryption overhead on FiQA. usage: enc.py plain|enc SEED"""
import sys, os, json, time, random, gzip, subprocess, re
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sys2 import make, corpus, R, R2
mode, seed = sys.argv[1], int(sys.argv[2])
fn = f"{R2}/results/raw/enc/{mode}_s{seed}.json.gz"; os.makedirs(os.path.dirname(fn), exist_ok=True)
if os.path.exists(fn): sys.exit()
D = corpus("fiqa"); n = D["n"]; rng = random.Random(seed); docs = rng.sample(range(n), n)
acl = {d: ("markeralpha" if i < 100 else "markerbeta" if i < 2100 else "rest") for i, d in enumerate(docs)}
perms = chr(65 + seed) * 32   # benchmark-only key
S = make("mongreldb", "fiqa", f"e{seed}", [], True, text=True, key=perms if mode == "enc" else "")
try:
    t = time.time(); S.load([(d, 0, d, acl[d]) for d in range(n)]); load = time.time() - t
    qs = rng.sample(range(648), 300); res = {}
    for a in ("markeralpha", "markerbeta", "rest"):
        for q in qs[:10]: S.search(a, 2 * n + q)
        o = []
        for q in qs: S.search(a, 2 * n + q); o.append(S.tl.last["us"] / 1e3)
        res[a] = o
    w = []
    for i in range(30):
        d = docs[3000 + i]; t = time.perf_counter(); S.write([], [(d, 1, d + n, acl[d])], []); w.append((time.perf_counter() - t) * 1e3)
    S.rpc(op="checkpoint"); ref = [S.search("markeralpha", 2 * n + q) for q in qs[:50]]
    S.reopen(); open_ms = S.open_us / 1e3
    same = sum(S.search("markeralpha", 2 * n + q) == r for q, r in zip(qs[:50], ref))
    S.rpc(op="quit"); S.p.wait(); size = S.size()
    # plaintext scan: acl markers, verbatim text snippets, raw vector bytes
    blob = b"".join(open(os.path.join(r, f), "rb").read() for r, _, fs in os.walk(S.dir) for f in fs)
    snips = [m.group(0).encode() for d in docs[:300] for m in [re.search(r"[A-Za-z ]{24}", D["texts"][d])] if m][:100]
    scan = dict(marker=blob.count(b"markerbeta"), snippets=len(snips), snippets_found=sum(s in blob for s in snips), vectors_found=sum(D["V"][d][:8].tobytes() in blob for d in docs[:100]))
    cfg = dict(path=S.dir + "/db", vec=f"{R2}/data/fiqa.f32", sparse="", text="", port=59999, rls=False, users=[], history=None, key="Z" * 32 if mode == "enc" else "", reopen=True)
    wrong = None
    if mode == "enc":
        wrong = {}
        for nm, k in (("wrong_key", "Z" * 32), ("no_key", "")):
            cfg["key"] = k
            try: p = subprocess.run([f"{R}/cargo_target/release/mdb2", json.dumps(cfg)], capture_output=True, text=True, timeout=10); wrong[nm] = "READY" not in p.stdout
            except subprocess.TimeoutExpired: wrong[nm] = False
    json.dump(dict(mode=mode, seed=seed, load_s=load, lat=res, write_ms=w, open_ms=open_ms, same=same, size=size, scan=scan, rejected=wrong), gzip.open(fn, "wt"))
    print(mode, seed, "load %.1f" % load, {a: round(float(np.median(v)), 3) for a, v in res.items()}, "w %.1f open %.1f" % (np.median(w), open_ms), same, size, scan, wrong, flush=True)
finally: S.close()

