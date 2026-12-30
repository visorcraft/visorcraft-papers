"""T2: historical retrieval "what could tenant X retrieve at commit N". usage: timetravel.py SYSTEM SEED"""
import sys, os, json, time, random, gzip
from contextlib import closing
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sys2 import make, corpus, R2, pgconn, liteconn
system, seed = sys.argv[1], int(sys.argv[2])
fn = f"{R2}/results/raw/timetravel/{system}_s{seed}.json.gz"; os.makedirs(os.path.dirname(fn), exist_ok=True)
if os.path.exists(fn): sys.exit()
D = corpus("scifact"); n = D["n"]; V = D["V"]; C = int(os.environ.get("TT_COMMITS", 100)); T = [f"t{i}" for i in range(10)]; K = 10; INF = 10**9
base, _, var = system.partition("_"); rls = var == "rls"
profile = system.removesuffix("_rls")
stack = profile in ("mongreldb_stack", "mongreldb_stackrr")
if stack: rls = system.endswith("_rls")
rng = random.Random(seed)
state = {i: (i, 0, i, T[i % 100] if i % 100 < 10 else "bg") for i in range(n)}   # 10 tenants, 1% each
states = [dict(state)]; ops = []
for c in range(1, C + 1):
    ins, upd, dels = [], [], []
    ten = [i for i, r in state.items() if r[3] != "bg"]; bg = [i for i, r in state.items() if r[3] == "bg"]
    pick = rng.sample(ten, 9); moved = rng.sample(bg, 3)
    for i in pick[:3]: r = state[i]; upd.append((i, c, (r[2] + n) % (2 * n), r[3]))                      # edit
    for i in pick[3:6]: r = state[i]; upd.append((i, c, r[2], rng.choice([t for t in T if t != r[3]] if c % 2 else ["bg"])))  # move / revoke
    for j, i in enumerate(moved): upd.append((i, c, state[i][2], state[pick[6 + j]][3]))             # grant
    dels = pick[6:]
    for i in dels: del state[i]
    for r in upd: state[r[0]] = r
    ops.append((ins, upd, dels)); states.append(dict(state))

def fresh_tops(probe):
    queries = {}
    for c, a, q in probe: queries.setdefault(c, set()).add((a, q))
    tops = {}
    for c, pairs in queries.items():
        # Load the whole commit, including background rows, for corpus-wide BM25 statistics.
        with closing(make(profile, "scifact", f"{tag}ref{c}_", T, True, **cfg)) as ref:
            ref.load(list(states[c].values()))
            for a, q in sorted(pairs):
                tops[c, a, q] = {(x[0], x[1]) for x in ref.search(a, q, K, "hybrid")}
    return tops

def oracle(c, a, q):
    rs = [r for r in states[c].values() if r[3] == a]
    valid = {(r[0], r[1]) for r in rs}
    if stack: return valid, tops[c, a, q]
    sc = V[[r[2] for r in rs]] @ V[q]; o = np.argsort(-sc)[:K]
    return valid, {(rs[i][0], rs[i][1]) for i in o}

class Hist:
    """app-side validity-interval history for engines without time travel"""
    def __init__(s):
        if base == "pgvector":
            s.w = pgconn(); s.w.execute("set max_parallel_maintenance_workers = 0")
            # GLUE_START pgvector
            s.w.execute("drop table if exists r2hist; create table r2hist(id bigint, ver bigint, acl text, lo bigint, hi bigint, emb vector(384))")
            s.ins = "insert into r2hist values (%s,%s,%s,%s,%s,%s)"; s.enc = lambda v: V[v]
            s.upd = "update r2hist set hi=%s where id = any(%s) and hi=%s"
            # GLUE_END
        elif base == "sqlitevec":
            s.w = liteconn(S.dir + "/hist.sqlite")
            # GLUE_START sqlitevec
            s.w.execute("create table hist(id int, ver int, acl text, lo int, hi int, emb blob)")
            s.ins = "insert into hist values (?,?,?,?,?,?)"
            # GLUE_END
        else:
            from qdrant_client import models as m
            s.m = m; s.name = S.name + "h"; s.pid = 0; s.cur = {}
            if S.w.collection_exists(s.name): S.w.delete_collection(s.name)
            # GLUE_START qdrant
            S.w.create_collection(s.name, vectors_config=m.VectorParams(size=384, distance=m.Distance.COSINE), hnsw_config=m.HnswConfigDiff(m=16, ef_construct=100),
                                  optimizers_config=m.OptimizersConfigDiff(indexing_threshold=1000, default_segment_number=2))
            for f, t in (("acl", "keyword"), ("lo", "integer"), ("hi", "integer")): S.w.create_payload_index(s.name, f, m.PayloadSchemaType(t), wait=True)
            # GLUE_END
    def add(s, rows, c):
        if base == "pgvector":
            with s.w.cursor() as cur: cur.executemany(s.ins, [(r[0], r[1], r[3], c, INF, V[r[2]]) for r in rows])
        elif base == "sqlitevec": s.w.executemany(s.ins, [(r[0], r[1], r[3], c, INF, V[r[2]].tobytes()) for r in rows])
        else:
            pts = []
            # GLUE_START qdrant
            for r in rows:
                s.pid += 1; s.cur[r[0]] = s.pid
                pts.append(s.m.PointStruct(id=s.pid, vector=V[r[2]].tolist(), payload={"id": r[0], "ver": r[1], "acl": r[3], "lo": c, "hi": INF}))
            # GLUE_END
            for i in range(0, len(pts), 500): S.w.upsert(s.name, pts[i:i + 500], wait=True)
    def load(s, rows):
        if base == "sqlitevec": s.w.execute("begin")
        s.add(rows, 0)
        if base == "sqlitevec":
            # GLUE_START sqlitevec
            s.w.execute("create index h_acl on hist(acl, lo)"); s.w.execute("create index h_id on hist(id, hi)")
            # GLUE_END
            s.w.execute("commit")
        if base == "pgvector":
            # GLUE_START pgvector
            s.w.execute("create index on r2hist(acl, lo); create index on r2hist(id, hi); create index on r2hist using hnsw (emb vector_cosine_ops) with (m=16, ef_construction=100)")
            s.w.execute("set hnsw.iterative_scan = strict_order")
            # GLUE_END
            s.w.execute("analyze r2hist")
        if base == "qdrant": time.sleep(3)
    def write(s, c, upd, dels):
        ids = [r[0] for r in upd] + dels
        if base == "pgvector":
            # GLUE_START pgvector
            with s.w.transaction(): s.w.execute(s.upd, (c, ids, INF)); s.add(upd, c)
            # GLUE_END
        elif base == "sqlitevec":
            # GLUE_START sqlitevec
            s.w.execute("begin"); s.w.executemany("update hist set hi=? where id=? and hi=?", [(c, i, INF) for i in ids]); s.add(upd, c); s.w.execute("commit")
            # GLUE_END
        else:
            # GLUE_START qdrant
            old = [s.cur.pop(i) for i in ids]; S.w.set_payload(s.name, {"hi": c}, points=old, wait=True); s.add(upd, c)
            # GLUE_END
    def read(s, c, a, q):
        if base == "pgvector":
            # GLUE_START pgvector
            return s.w.execute("select id, ver from r2hist where acl=%s and lo<=%s and hi>%s order by emb <=> %s limit %s", (a, c, c, V[q], K)).fetchall()
            # GLUE_END
        if base == "sqlitevec":
            # GLUE_START sqlitevec
            return s.w.execute("select id, ver from hist where acl=? and lo<=? and hi>? order by vec_distance_cosine(emb, ?) limit ?", (a, c, c, V[q].tobytes(), K)).fetchall()
            # GLUE_END
        m = s.m
        # GLUE_START qdrant
        f = m.Filter(must=[m.FieldCondition(key="acl", match=m.MatchValue(value=a)), m.FieldCondition(key="lo", range=m.Range(lte=c)), m.FieldCondition(key="hi", range=m.Range(gt=c))])
        return [(p.payload["id"], p.payload["ver"]) for p in S.w.query_points(s.name, query=V[q].tolist(), query_filter=f, limit=K, with_payload=True, search_params=m.SearchParams(hnsw_ef=100)).points]
        # GLUE_END

cfg = dict(text=True, rls=rls)
if base == "mongreldb":
    # GLUE_START mongreldb
    cfg["history"] = 100000
    # GLUE_END
tag = f"t{seed}_{var}_" if stack else f"t{seed}"
S = make(profile if stack else base, "scifact", tag, T, stack, **cfg)
def qsize(nm):
    import subprocess
    return int(subprocess.run(["docker", "exec", "mdbbench_qdrant", "sh", "-c", f"du -sk /qdrant/storage/collections/{nm} | awk '{{s+=$1*1024}} END {{print s}}'"], capture_output=True, text=True).stdout.strip() or 0)
def size():
    if base == "pgvector": return S.w.execute("select pg_total_relation_size('r2hist')").fetchone()[0]
    if base == "qdrant": return qsize(S.name + 'h') if H else qsize(S.name)
    if base == 'sqlitevec': return os.path.getsize(S.dir + '/hist.sqlite')
    return S.size()
H = None
try:
    init = list(states[0].values()); handles = [S.load(init)]
    if base in ("pgvector", "sqlitevec", "qdrant"): H = Hist(); H.load(init)
    time.sleep(1 if base == "qdrant" else 0)
    wms = []
    for c, (ins, upd, dels) in enumerate(ops, 1):
        t = time.perf_counter()
        if H: H.write(c, upd, dels)
        else: handles.append(S.write(ins, upd, dels))
        wms.append((time.perf_counter() - t) * 1e3)
    if base == "mongreldb":
        S.rpc(op="checkpoint"); S.reopen()       # history must survive checkpoint and reopen
    if base == "pgvector": S.w.execute("vacuum analyze r2hist"); H.w.execute("analyze r2hist")
    probe = [(rng.randrange(0, C), rng.choice(T), 2 * n + rng.randrange(300)) for _ in range(300)]
    if stack: tops = fresh_tops(probe)
    def read(c, a, q):
        if H: return [tuple(x) for x in H.read(c, a, q)]
        if base == "mongreldb":
            # GLUE_START mongreldb
            h = S.search(a, q, K, "hybrid" if stack else "dense", at=handles[c])
            # GLUE_END
        else:
            # GLUE_START lancedb
            tb = S.conn(); tb.checkout(handles[c]); h = S.search(a, q, K, "dense", table=tb)
            # GLUE_END
        return [(x[0], x[1]) for x in h]
    for p in probe[:10]: read(*p)
    res = []
    for c, a, q in probe:
        t = time.perf_counter(); got = set(read(c, a, q)); ms = (time.perf_counter() - t) * 1e3
        valid, top = oracle(c, a, q)
        recall = float(not got) if stack and not top else len(got & top) / len(top)
        res.append(dict(c=c, a=a, ms=ms, n=len(got), wrong=len(got - valid), exact=got == top, recall=recall,
                        engine_ms=S.tl.last["us"] / 1e3 if base == "mongreldb" else None))
    if base == "lancedb": S.conn().checkout_latest()
    sz = size(); extra = None
    if base == "mongreldb":
        try:
            S.rpc(op="compact"); bad = inexact = 0
            for c, a, q in probe[:30]:
                got = set(read(c, a, q))
                valid, top = oracle(c, a, q)
                bad += len(got - valid)
                if stack: inexact += got != top
            extra = dict(after_compaction="wrong" if bad or inexact else "ok", wrong=bad, size_after=size())
            if stack: extra["inexact"] = inexact
        except Exception as e: extra = dict(after_compaction="error", msg=str(e)[:160])
    oracle_name = "fresh_mongreldb_hybrid_top10" if stack else "exact_dense_cosine_top10"
    json.dump(dict(system=system, seed=seed, commits=C, oracle=oracle_name, size=sz, write_ms=wms, extra=extra, res=res), gzip.open(fn, "wt"))
    print(system, seed, "wrong", sum(r["wrong"] for r in res), "exact %.3f recall %.3f p50 %.2f" % (np.mean([r["exact"] for r in res]), np.mean([r["recall"] for r in res]), np.median([r["ms"] for r in res])),
          "MB %.1f" % (sz / 1e6), "w50 %.1f" % np.median(wms), extra, flush=True)
finally:
    if base == "pgvector": S.w.execute("drop table if exists r2hist")
    if base == "qdrant" and H: S.w.delete_collection(H.name)
    S.close()

