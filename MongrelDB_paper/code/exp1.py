"""Experiment 1: correctness of permission-filtered vector search under concurrent churn.
usage: python code/exp1.py SYSTEM SEED LEVEL [--n N] [--q Q] [--out DIR]"""
import os, sys, json, time, argparse, threading, random, gzip, bisect, math, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from systems import CLS, ROOT

ACTIVE = {"50": 1, "10": 1, "1": 4, "0.1": 6}   # queried and churned groups per tier
K = 10; READERS = 4; WARM = 40
LEVELS = {"none": 0, "low": 30, "high": 120}   # commits
PER_COMMIT = 2   # groups touched per commit, 10 row operations each
SELS = [("50", .5, 1), ("10", .1, 1), ("1", .01, 10), ("0.1", .001, 100)]

def workload(seed, n, ncom, nq, nb, qoff, nspare):
    rng = random.Random(seed)
    ids = list(range(n + nspare)); rng.shuffle(ids)
    init, spare = ids[:n], ids[n:]
    sel_of, st, pos, tiers = {}, {}, 0, {}
    for s, f, g in SELS:
        for i in range(g):
            name = f"g{s.replace('.', 'p')}_{i}"; c = int(round(f * n)); sel_of[name] = s
            tiers.setdefault(s, []).append(name)
            for d in init[pos:pos + c]: st[d] = [0, 0, name]
            pos += c
    for d in init[pos:]: st[d] = [0, 0, "other"]
    row = lambda d: (d, st[d][0], d * 4 + st[d][1], st[d][2], "doc")
    base = [row(d) for d in init]
    for s in tiers: tiers[s] = sorted(rng.sample(tiers[s], min(ACTIVE[s], len(tiers[s]))))
    active = {g for s in tiers for g in tiers[s]}
    by = {g: [] for g in sorted(active)}
    for d in sorted(init):
        if st[d][2] in active: by[st[d][2]].append(d)
    others = sorted(d for d in init if st[d][2] == "other")
    allg = {g: list(v) for g, v in by.items()}
    commits, focus, sp = [], [], 0
    for c in range(1, ncom + 1):
        ins, upd, dels, fc, retired = [], [], [], [], []
        chosen = []
        for _ in range(PER_COMMIT):
            pool = [g for g in tiers[rng.choice([s for s, _, _ in SELS])] if g not in chosen]
            if pool: chosen.append(rng.choice(pool))
        for g in chosen:
            mem = by[g]; mset = set(mem); a = rng.choice(mem)
            pick = [a] + [int(x) for x in nb[a] if int(x) in mset and int(x) != a][:5]
            while len(pick) < 6:
                x = rng.choice(mem)
                if x not in pick: pick.append(x)
            # per group: 3 content updates, 1 delete, 1 insert, 2 revocations, 2 grants
            for d in pick[:3]:
                st[d][0] += 1; st[d][1] = (st[d][1] + rng.randint(1, 3)) % 4; upd.append(row(d))
            gone, rev = pick[3], pick[4:6]
            for d in pick[3:6]: mem.remove(d)
            dels.append(gone); del st[gone]
            for d in rev:
                st[d][0] += 1; st[d][2] = "other"; upd.append(row(d)); retired.append(d)
            for _ in rev:
                i = rng.randrange(len(others)); d = others[i]; others[i] = others[-1]; others.pop()
                st[d][0] += 1; st[d][2] = g; mem.append(d); upd.append(row(d))
            d = spare[sp]; sp += 1; st[d] = [0, 0, g]; mem.append(d); ins.append(row(d))
            fc.append((g, a, rev[0], gone))
        others.extend(retired)
        commits.append((ins, upd, dels)); focus.append(fc)
    qs = []
    for i in range(nq + WARM):
        j = i - WARM
        s = SELS[i % 4][0]
        second = j >= 0 and (j // 4) % 2 == 1
        if ncom and second:
            # hot: probe a row touched by a nearby commit, as the caller who owned it before that commit
            tgt = int(j * ncom / nq)
            cand = [(c, f) for c in range(max(0, tgt - 3), min(ncom, tgt + 4)) for f in focus[c] if sel_of[f[0]] == s]
            if cand:
                c, f = rng.choice(cand)
                qs.append(dict(acl=f[0], sel=s, vec=rng.choice(f[1:]) * 4, kind="hot", target=c + 1)); continue
        g = rng.choice(tiers[s])
        if second and not ncom:
            qs.append(dict(acl=g, sel=s, vec=rng.choice(allg[g]) * 4, kind="member")); continue
        qs.append(dict(acl=g, sel=s, vec=qoff + rng.randrange(2000), kind="natural"))
    return base, commits, qs, sorted(active)


class Oracle:
    def __init__(self, base, commits, V):
        self.V = V; self.h = {}
        for r in base: self.h[r[0]] = [[0, 10**9, r]]
        def close(d, c): self.h[d][-1][1] = c
        for c, (ins, upd, dels) in enumerate(commits, 1):
            for d in dels: close(d, c)
            for r in upd: close(r[0], c); self.h[r[0]].append([c, 10**9, r])
            for r in ins: self.h[r[0]] = [[c, 10**9, r]]
        g = {}
        for d, hs in self.h.items():
            for s, e, r in hs: g.setdefault(r[3], []).append((r[0], r[1], r[2], s, min(e, 2**31 - 1)))
        self.g = {k: np.array(v, dtype=np.int64) for k, v in g.items()}
    def ver(self, d, v):
        for x in self.h.get(d, []):
            if x[2][1] == v: return x
    def at(self, d, c):
        for x in self.h.get(d, []):
            if x[0] <= c < x[1]: return x

def judge(O, q, hits, lo, hi):
    acl, k = q["acl"], K
    vs = [O.ver(h[0], h[1]) for h in hits]
    res = dict(unknown=int(sum(v is None for v in vs)))
    ok = [(h, v) for h, v in zip(hits, vs) if v]
    s_max = max([v[0] for _, v in ok], default=0); e_min = min([v[1] for _, v in ok], default=10**9)
    L, R = max(lo, s_max), min(hi, e_min - 1)
    if L <= R:
        # any state in [L,R] explains the hits; prefer one where enough rows exist
        G = O.g[acl]
        cands = sorted({L, R} | {int(x) for x in np.concatenate([G[:, 3], G[:, 4]]) if L <= x <= R})
        x = max(cands, key=lambda c: -min(k, int(((G[:, 3] <= c) & (G[:, 4] > c)).sum())))
    else:
        x = min(range(lo, hi + 1), key=lambda c: sum(not (v[0] <= c < v[1]) for _, v in ok))
    # per-row checks use the whole window [lo, hi], so a row is only blamed if no admissible state explains it
    stale = future = unauth = revoked = mismatch = dup = 0
    good, seen = [], set()
    for h, v in ok:
        d = h[0]
        if d in seen: dup += 1; continue
        seen.add(d)
        if len(h) > 3 and h[3] != v[2][3]: mismatch += 1
        auth_then = v[2][3] == acl
        if not auth_then: unauth += 1
        if v[1] <= lo:
            stale += 1; cur = O.at(d, lo)
            if auth_then and cur is not None and cur[2][3] != acl: revoked += 1
        if v[0] > hi: future += 1
        dist = 1 - float(O.V[v[2][2]] @ O.V[q["vec"]])
        if abs(dist - h[2]) > 2e-3: mismatch += 1
        if auth_then and (v[0] <= x < v[1] or (L > R and v[1] > lo and v[0] <= hi)): good.append(dist)
    G = O.g[acl]; E = G[(G[:, 3] <= x) & (G[:, 4] > x)]
    want = min(k, len(E))
    dists = 1 - O.V[E[:, 2]] @ O.V[q["vec"]]
    thr = np.partition(dists, want - 1)[want - 1] if want else 0
    hitn = min(want, sum(g <= thr + 1e-5 for g in good))
    res.update(at=x, n_elig=len(E), returned=len(hits), stale=stale, future=future, unauth=unauth, revoked=revoked, mismatch=mismatch, dup=dup,
               mixed=int(s_max >= e_min), underfill=int(len(hits) < want), missing=max(0, want - len(hits)),
               recall=float(hitn / want) if want else 1.0, outside=int(not (L <= R)))
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system"); ap.add_argument("seed", type=int); ap.add_argument("level")
    ap.add_argument("--n", type=int, default=20000); ap.add_argument("--mode", default="both"); ap.add_argument("--q", type=int, default=800)
    ap.add_argument("--commits", type=int); ap.add_argument("--out", default=f"{ROOT}/results/raw/exp1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sysname = a.system + {"both": "", "auth": "_rlsonly", "default": "_default"}[a.mode]
    tag = f"{sysname}_{a.level}_s{a.seed}"; fn = f"{a.out}/{tag}.json.gz"
    if os.path.exists(fn): print("skip", tag); return
    meta = json.load(open(f"{ROOT}/data/exp1_meta.json")); nb = np.load(f"{ROOT}/data/exp1_nb.npy")
    ncom = LEVELS[a.level] if a.commits is None else a.commits
    base, commits, qs, users = workload(a.seed, a.n, ncom, a.q, nb, meta["query_offset"], meta["n_docs"] - a.n)
    users = sorted({q["acl"] for q in qs})
    S = CLS[a.system](f"e1{a.system}", f"{ROOT}/data/exp1.f32", users, {"mode": a.mode})
    try:
        t0 = time.time(); snap0 = S.load(base); load_s = time.time() - t0
        print(tag, "loaded", round(load_s, 1), getattr(S, "info", ""), flush=True)
        O = Oracle(base, commits, S.V)
        for q in qs[:WARM]: S.search(q["acl"], q["vec"], K)
        qs = qs[WARM:]
        cv = threading.Condition(); ctr = {"started": 0, "acked": 0, "next": 0}; wlog = []; rlog = [None] * len(qs); stop = []
        nq = len(qs)
        mine = [list(range(r, nq, READERS)) for r in range(READERS)]
        T0 = [0]
        bar = threading.Barrier(READERS + 1, action=lambda: T0.__setitem__(0, time.perf_counter()))
        now = lambda: time.perf_counter() - T0[0]
        def reader(r):
            try:
                for u in {qs[i]["acl"] for i in mine[r]}: S.conn(u if a.system == "pgvector" else "c")
            finally: bar.wait()
            for i in mine[r]:
                q = qs[i]
                with cv:
                    if ncom:
                        need = int(i * ncom / nq)
                        cv.wait_for(lambda: ctr["acked"] >= need or stop)
                    lo = ctr["acked"]; ctr["next"] += 1; cv.notify_all()
                t = now()
                try: hits, info = S.search(q["acl"], q["vec"], K); err = None
                except Exception as e: hits, info, err = [], {}, repr(e)[:300]
                e = now()
                with cv: hi = ctr["started"]
                rlog[i] = dict(i=i, **q, lo=lo, hi=hi, ms=(e - t) * 1e3, t=t, hits=hits, info=info, err=err)
        def writer():
            bar.wait()
            try:
                for c, (ins, upd, dels) in enumerate(commits, 1):
                    with cv:
                        cv.wait_for(lambda: ctr["next"] * ncom / nq >= c - 3)
                        ctr["started"] = c
                    t = now(); sn = S.write(ins, upd, dels); e = now()
                    with cv: ctr["acked"] = c; cv.notify_all()
                    wlog.append(dict(c=c, t=t, ms=(e - t) * 1e3, snap=sn, nops=len(ins) + len(upd) + len(dels)))
            except Exception:
                traceback.print_exc()
                with cv: stop.append(traceback.format_exc()[-500:]); cv.notify_all()
        th = [threading.Thread(target=reader, args=(r,)) for r in range(READERS)] + [threading.Thread(target=writer)]
        for t in th: t.start()
        for t in th: t.join()
        dur = max([r["t"] + r["ms"] / 1e3 for r in rlog] + [w["t"] + w["ms"] / 1e3 for w in wlog])
        if stop: raise RuntimeError(stop[0])
        epochs = [snap0] + [w["snap"] for w in wlog] if snap0 is not None and a.system == "mongreldb" else None
        for r in rlog:
            if r["err"] is None:
                r["j"] = judge(O, r, r["hits"], r["lo"], r["hi"])
                if epochs:   # strict check at the exact commit epoch the engine reports
                    x = bisect.bisect_right(epochs, r["info"]["snap"]) - 1
                    r["jx"] = judge(O, r, r["hits"], x, x)
        out = dict(system=sysname, mode=a.mode, seed=a.seed, level=a.level, n=a.n, k=K, readers=READERS, commits=ncom, load_s=load_s, dur_s=dur,
                   info=getattr(S, "info", None), loadavg=os.getloadavg(), writes=wlog, reads=rlog)
        with gzip.open(fn + ".tmp", "wt") as f: json.dump(out, f)
        os.replace(fn + ".tmp", fn)
        ok = [r for r in rlog if r["err"] is None]
        print(tag, "dur", round(dur, 1), "err", nq - len(ok), [r["err"] for r in rlog if r["err"]][:1])
        for s, _, _ in SELS:
            J = [r for r in ok if r["sel"] == s]
            if J: print(f"  sel {s}: recall {np.mean([r['j']['recall'] for r in J]):.3f} p50 {np.median([r['ms'] for r in J]):.1f}ms", {m: sum(r["j"][m] for r in J) for m in ["unknown","stale","future","unauth","revoked","mismatch","dup","mixed","underfill"]})
        if wlog: print("  write p50", round(np.median([w["ms"] for w in wlog]), 1))
    finally: S.close()

if __name__ == "__main__": main()

