"""Round 2 adapters. Row = (id, ver, vec, acl). search() hits are [id, ver, acl, legs]."""
import os, sys, json, socket, subprocess, threading, shutil, time, sqlite3, datetime, pickle, re
import numpy as np
R = os.environ.get("FV_ROOT", os.path.join(os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))), "retrieval_stack")); R2 = R + "/round2"
M_HNSW, EFC, EFS, CK = 16, 100, 100, 50
SYSTEMS = ["mongreldb", "pgvector", "lancedb", "qdrant", "sqlitevec"]
_cache = {}
def corpus(name):
    if name not in _cache:
        d = pickle.load(open(f"{R2}/data/{name}.pkl", "rb")); d["V"] = np.fromfile(f"{R2}/data/{name}.f32", np.float32).reshape(-1, 384); d["name"] = name
        _cache[name] = d
    return _cache[name]
def du(p): return sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(p) for f in fs)

class Base:
    def __init__(self, ds, tag, users=(), hybrid=False, **cfg):
        self.D = corpus(ds); self.V = self.D["V"]; self.T = self.D["texts"]; self.name = "r2" + tag; self.users = list(users); self.hy = hybrid; self.cfg = cfg
        self.dir = f"{R2}/dbstate/{self.name}"; shutil.rmtree(self.dir, ignore_errors=True); os.makedirs(self.dir)
        self.tl = threading.local(); self.conns = []
    def conn(self):
        if not hasattr(self.tl, "c"): self.tl.c = self.open(); self.conns.append(self.tl.c)
        return self.tl.c
    def size(self): return du(self.dir)
    def close(self): shutil.rmtree(self.dir, ignore_errors=True)
    def qtok(self, vec):
        i = vec - 2 * self.D["n"]
        return self.D["toks"][i] if i >= 0 else list(dict.fromkeys(w for w in re.findall(r"[a-z0-9_]+", self.T[vec].lower()) if len(w) > 3))[:12]

class Mongrel(Base):
    def __init__(self, ds, tag, users=(), hybrid=False, **cfg):
        super().__init__(ds, tag, users, hybrid, **cfg); self.start(False)
    def start(self, reopen):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        ds = self.D["name"]; sp = ("bm25" if self.cfg.get("bm25") else "v1" if self.cfg.get("v1") else f"{R2}/data/{ds}.sparse") if self.hy else ""
        c = dict(path=self.dir + "/db", vec=f"{R2}/data/{ds}.f32", sparse=sp, text=(f"{R2}/data/{ds}.txt.json" if self.cfg.get("text") or self.cfg.get("v1") or self.cfg.get("bm25") else ""), n=self.D["n"],
                 port=self.port, rls=self.cfg.get("rls", False), users=self.users, history=self.cfg.get("history"), key=self.cfg.get("key", ""), reopen=reopen)
        if "profile" in self.cfg:
            c.update(profile=self.cfg["profile"], rrf=self.cfg.get("rrf"))
        self.log = open(f"{R2}/logs/adapter_{self.name}.log", "a")
        self.p = subprocess.Popen([f"{R}/cargo_target/release/mdb2", json.dumps(c)], stdout=subprocess.PIPE, stderr=self.log, text=True)
        l = self.p.stdout.readline()
        if not l.startswith("READY"): raise RuntimeError(open(self.log.name).read()[-800:])
        self.open_us = int(l.split()[1]); self.conns = []; self.tl = threading.local()
    def open(self):
        s = socket.create_connection(("127.0.0.1", self.port)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); return s.makefile("rwb")
    def rpc(self, **q):
        f = self.conn(); f.write(json.dumps(q).encode() + b"\n"); f.flush(); r = json.loads(f.readline())
        if "err" in r: raise RuntimeError(r["err"])
        return r
    def load(self, rows): return self.rpc(op="load", rows=rows)["epoch"]
    def write(self, ins, upd, dels): return self.rpc(op="write", put=ins, upd=upd, **{"del": dels})["epoch"]
    def search(self, acl, vec, k=10, leg="hybrid", **kw):
        r = self.rpc(op="search", acl=acl, vec=vec, k=k, leg=leg, ck=CK if leg == "hybrid" else k, **kw); self.tl.last = r; return r["hits"]
    def reopen(self): self.rpc(op="quit"); self.p.wait(); self.start(True)
    def close(self):
        if self.p.poll() is None:
            try: self.rpc(op="quit"); self.p.wait(30)
            except Exception: self.p.kill()
        self.log.close()
        if os.path.getsize(self.log.name) == 0: os.remove(self.log.name)
        super().close()

def pgconn():
    import psycopg
    from pgvector.psycopg import register_vector
    c = psycopg.connect("host=127.0.0.1 port=55440 user=postgres dbname=postgres", autocommit=True); register_vector(c)
    c.execute(f"set hnsw.ef_search={EFS}"); return c

class Pg(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.w = pgconn(); t = self.t = self.name
        self.w.execute(f"drop table if exists {t}")
        self.w.execute(f"create table {t}(id bigint primary key, ver bigint, acl text, emb vector(384), tsv tsvector)")
    def args(self, r): return (r[0], r[1], r[3], self.V[r[2]], self.T[r[2]])
    def load(self, rows):
        w, t = self.w, self.t
        w.execute(f"create temp table stage(id bigint, ver bigint, acl text, emb vector(384), body text)")
        with w.cursor().copy("copy stage from stdin with (format binary)") as cp:
            cp.set_types(["int8", "int8", "text", "vector", "text"])
            for r in rows: cp.write_row(self.args(r))
        w.execute(f"insert into {t} select id, ver, acl, emb, to_tsvector('english', body) from stage"); w.execute("drop table stage")
        w.execute(f"create index on {t} using hnsw (emb vector_cosine_ops) with (m={M_HNSW}, ef_construction={EFC})")
        w.execute(f"create index on {t}(acl)"); w.execute(f"create index on {t} using gin(tsv)")
        if self.cfg.get("rls"):
            w.execute(f"alter table {t} enable row level security; grant select on {t} to mdb_reader; create policy acl on {t} for select to mdb_reader using (acl = current_setting('app.acl'))")
        w.execute(f"vacuum analyze {t}")
    def write(self, ins, upd, dels):
        with self.w.transaction(), self.w.cursor() as cur:
            cur.executemany(f"insert into {self.t} values (%s,%s,%s,%s,to_tsvector('english',%s)) on conflict (id) do update set ver=excluded.ver, acl=excluded.acl, emb=excluded.emb, tsv=excluded.tsv", [self.args(r) for r in list(ins) + list(upd)])
            if dels: cur.execute(f"delete from {self.t} where id = any(%s)", (list(dels),))
    def open(self):
        c = pgconn()
        if self.cfg.get("rls"): c.execute("set role mdb_reader")
        return c
    def search(self, acl, vec, k=10, leg="hybrid"):
        c = self.conn()
        if self.cfg.get("rls") and getattr(self.tl, "who", None) != acl:
            c.execute("select set_config('app.acl', %s, false)", (acl,)); self.tl.who = acl
        # GLUE_START
        f = "acl = %(acl)s" if acl else "true"
        p = dict(acl=acl, v=self.V[vec], q=" | ".join(self.qtok(vec)) or "zzzz", k=k, ck=CK if leg == "hybrid" else k)
        d = f"select id, ver, acl, row_number() over (order by dist) r from (select id, ver, acl, emb <=> %(v)s dist from {self.t} where {f} order by dist limit %(ck)s) x"
        s = f"select id, ver, acl, rank() over (order by ts_rank(tsv, q, 1) desc) r from {self.t}, to_tsquery('english', %(q)s) q where {f} and tsv @@ q order by r limit %(ck)s"
        if leg == "hybrid":
            sql = (f"with d as ({d}), s as ({s}) select id, ver, acl, coalesce((select 'd' where d.r is not null),'') || coalesce((select 's' where s.r is not null),'') "
                   f"from d full outer join s using (id, ver, acl) order by coalesce(1.0/({int(self.cfg.get('rrf', 60))}+d.r),0)+coalesce(1.0/({int(self.cfg.get('rrf', 60))}+s.r),0) desc, id limit %(k)s")
        else: sql = f"select id, ver, acl, '{leg[0]}' from ({d if leg == 'dense' else s}) z order by r"
        return [list(r) for r in c.execute(sql, p).fetchall()]
        # GLUE_END
    def close(self):
        for c in self.conns: c.close()
        self.w.execute(f"drop table if exists {self.t}"); self.w.close(); super().close()

class Lance(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        import lancedb, pyarrow as pa
        self.pa = pa; self.db = lancedb.connect(self.dir, read_consistency_interval=datetime.timedelta(0))
        self.schema = pa.schema([("id", pa.int64()), ("ver", pa.int64()), ("acl", pa.string()), ("emb", pa.list_(pa.float32(), 384))] + ([("body", pa.string())] if self.hy else []))
    def arrow(self, rows):
        d = {"id": [r[0] for r in rows], "ver": [r[1] for r in rows], "acl": [r[3] for r in rows], "emb": self.pa.FixedSizeListArray.from_arrays(self.pa.array(self.V[[r[2] for r in rows]].ravel()), 384)}
        if self.hy: d["body"] = [self.T[r[2]] for r in rows]
        return self.pa.table(d, schema=self.schema)
    def load(self, rows):
        from lancedb.index import HnswFlat, Bitmap, BTree, FTS
        self.t = self.db.create_table("docs", self.arrow(rows))
        self.t.create_index("emb", config=HnswFlat(distance_type="cosine", num_partitions=1, m=M_HNSW, ef_construction=EFC))
        self.t.create_index("id", config=BTree()); self.t.create_index("acl", config=Bitmap())
        if self.hy: self.t.create_index("body", config=FTS())
        return self.t.version
    def write(self, ins, upd, dels):
        up = list(ins) + list(upd); cond = "id in (" + ",".join(map(str, dels)) + ")"
        if up:
            b = self.t.merge_insert("id").when_matched_update_all().when_not_matched_insert_all()
            if dels: b = b.when_not_matched_by_source_delete(cond)
            b.execute(self.arrow(up))
        elif dels: self.t.delete(cond)
        return self.t.version
    def lq(self, v): return self.T[v].replace(chr(34), " ")
    def open(self): return self.db.open_table("docs")
    def search(self, acl, vec, k=10, leg="hybrid", table=None):
        t = table or self.conn()
        if self.cfg.get("pinned"):
            # GLUE3_START
            t.checkout_latest(); t.checkout(t.version)
            # GLUE3_END
        # GLUE_START
        if leg == "hybrid":
            from lancedb.rerankers import RRFReranker
            q = t.search(query_type="hybrid", vector_column_name="emb", fts_columns="body").vector(self.V[vec]).text(self.lq(vec)).distance_type("cosine").rerank(RRFReranker(K=self.cfg.get("rrf", 60), return_score="all"))
        elif leg == "dense": q = t.search(self.V[vec], vector_column_name="emb").distance_type("cosine").ef(EFS)
        else: q = t.search(self.lq(vec), query_type="fts", fts_columns="body")
        if acl: q = q.where(f"acl = '{acl}'", prefilter=True)
        r = q.select(["id", "ver", "acl"]).limit(CK if leg == "hybrid" else k).to_arrow().to_pylist()[:k]
        # GLUE_END
        return [[x["id"], x["ver"], x["acl"], ("d" if x.get("_distance") is not None or leg == "dense" else "") + ("s" if x.get("_score") is not None or leg == "sparse" else "")] for x in r]
    def close(self): self.conns.clear(); self.t = self.db = None; super().close()

def qclient():
    from qdrant_client import QdrantClient
    return QdrantClient(host="127.0.0.1", port=56433, grpc_port=56434, prefer_grpc=True, timeout=120, check_compatibility=False)
class Qdrant(Base):
    def open(self): return qclient()
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        from qdrant_client import models as m
        self.m = m; self.w = qclient()
        if self.w.collection_exists(self.name): self.w.delete_collection(self.name)
        self.w.create_collection(self.name, vectors_config={"d": m.VectorParams(size=384, distance=m.Distance.COSINE)},
            sparse_vectors_config={"s": m.SparseVectorParams()} if self.hy else None,
            hnsw_config=m.HnswConfigDiff(m=M_HNSW, ef_construct=EFC), optimizers_config=m.OptimizersConfigDiff(indexing_threshold=1000, default_segment_number=2))
        self.w.create_payload_index(self.name, "acl", m.PayloadSchemaType.KEYWORD, wait=True)
    def sv(self, v):
        s = self.D["sparse"][v]; return self.m.SparseVector(indices=list(s), values=list(s.values()))
    def pts(self, rows):
        return [self.m.PointStruct(id=r[0], vector={"d": self.V[r[2]].tolist(), **({"s": self.sv(r[2])} if self.hy else {})}, payload={"ver": r[1], "acl": r[3]}) for r in rows]
    def load(self, rows):
        for i in range(0, len(rows), 500): self.w.upsert(self.name, self.pts(rows[i:i+500]), wait=True)
        for _ in range(120):
            time.sleep(1); i = self.w.get_collection(self.name)
            if str(getattr(i.status, "value", i.status)) == "green" and (i.indexed_vectors_count or 0) > 0.8 * len(rows): break
    def write(self, ins, upd, dels):
        m = self.m; ops = []; up = list(ins) + list(upd)
        if up: ops.append(m.UpsertOperation(upsert=m.PointsList(points=self.pts(up))))
        if dels: ops.append(m.DeleteOperation(delete=m.PointIdsList(points=list(dels))))
        self.w.batch_update_points(self.name, ops, wait=True)
    def search(self, acl, vec, k=10, leg="hybrid"):
        m = self.m
        # GLUE_START
        f = m.Filter(must=[m.FieldCondition(key="acl", match=m.MatchValue(value=acl))]) if acl else None
        sp = m.SearchParams(hnsw_ef=EFS)
        if leg == "hybrid":
            r = self.conn().query_points(self.name, prefetch=[m.Prefetch(query=self.V[vec].tolist(), using="d", filter=f, params=sp, limit=CK),
                m.Prefetch(query=self.sv(vec), using="s", filter=f, limit=CK)], query=m.RrfQuery(rrf=m.Rrf(k=self.cfg["rrf"] + 1 if "rrf" in self.cfg else 60)), limit=k, with_payload=True).points
        elif leg == "dense": r = self.conn().query_points(self.name, query=self.V[vec].tolist(), using="d", query_filter=f, search_params=sp, limit=k, with_payload=True).points
        else: r = self.conn().query_points(self.name, query=self.sv(vec), using="s", query_filter=f, limit=k, with_payload=True).points
        return [[p.id, p.payload["ver"], p.payload["acl"], "ds" if leg == "hybrid" else leg[0]] for p in r]
        # GLUE_END
    def close(self):
        for c in self.conns: c.close()
        self.w.delete_collection(self.name); self.w.close(); super().close()

def liteconn(path):
    import sqlite_vec
    c = sqlite3.connect(path, isolation_level=None, check_same_thread=False, timeout=60)
    c.enable_load_extension(True); sqlite_vec.load(c); c.enable_load_extension(False); return c
def rrf_merge(d, s, k, constant=60):
    # GLUE2_START
    sc, legs = {}, {}
    for leg, rows in (("d", d), ("s", s)):
        for i, r in enumerate(rows):
            key = tuple(r); sc[key] = sc.get(key, 0) + 1 / (constant + 1 + i); legs[key] = legs.get(key, "") + leg
    return [list(x) + [legs[x]] for x in sorted(sc, key=lambda x: (-sc[x], x[0]))[:k]]
    # GLUE2_END
class Lite(Base):
    def open(self): return liteconn(self.dir + "/db.sqlite")
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.w = self.open(); w = self.w
        w.execute("pragma journal_mode=wal")
        w.execute("create virtual table vec using vec0(emb float[384] distance_metric=cosine, acl text " + ("partition key" if self.cfg.get("part") else "") + ", +ver integer" + (", chunk_size=256" if self.cfg.get("part") else "") + ")")
        w.execute("create table meta(id integer primary key, ver int, acl text)")
        w.execute("create virtual table fts using fts5(body, tokenize='porter unicode61')")
    def load(self, rows): self.write(rows, [], [])
    def write(self, ins, upd, dels):
        w = self.w; up = list(ins) + list(upd); gone = [(d,) for d in dels] + [(r[0],) for r in upd]
        w.execute("begin immediate")
        w.executemany("delete from vec where rowid=?", gone); w.executemany("delete from meta where id=?", gone); w.executemany("delete from fts where rowid=?", gone)
        w.executemany("insert into vec(rowid, emb, acl, ver) values (?,?,?,?)", [(r[0], self.V[r[2]].tobytes(), r[3], r[1]) for r in up])
        w.executemany("insert into meta values (?,?,?)", [(r[0], r[1], r[3]) for r in up])
        w.executemany("insert into fts(rowid, body) values (?,?)", [(r[0], self.T[r[2]]) for r in up])
        w.execute("commit")
    def search(self, acl, vec, k=10, leg="hybrid"):
        c = self.conn(); ck = CK if leg == "hybrid" else k; d = s = []
        txn = not self.cfg.get("notxn")
        if leg != "dense":
            mt = " OR ".join(f'"{w}"' for w in self.qtok(vec)) or '"zzzz"'
        # GLUE_START
        if txn: c.execute("begin")
        if leg != "sparse": d = c.execute("select rowid, ver, acl from vec where emb match ? and k = ?" + (" and acl = ?" if acl else "") + " order by distance", [self.V[vec].tobytes(), ck] + ([acl] if acl else [])).fetchall()
        if leg != "dense": s = c.execute("select m.id, m.ver, m.acl from fts join meta m on m.id = fts.rowid where fts match ?" + (" and m.acl = ?" if acl else "") + " order by fts.rank limit ?", [mt] + ([acl] if acl else []) + [ck]).fetchall()
        if txn: c.execute("commit")
        return rrf_merge(d, s, k, self.cfg.get("rrf", 60))
        # GLUE_END
    def close(self):
        for c in self.conns: c.close()
        self.w.close(); super().close()

CLS = dict(mongreldb=Mongrel, pgvector=Pg, lancedb=Lance, qdrant=Qdrant, sqlitevec=Lite)
def make(system, ds, tag, users=(), hybrid=False, **cfg):
    base, _, var = system.partition("_")
    rrf = re.fullmatch(r"(part)?rrf([0-9]+)", var)
    if rrf:
        if rrf[1] and base != "sqlitevec":
            raise ValueError("partitioned RRF is only available on sqlitevec")
        cfg["rrf"] = int(rrf[2])
        if not 1 <= cfg["rrf"] <= 2**32 - 1:
            raise ValueError("RRF constant must be a positive u32")
        if base == "qdrant" and cfg["rrf"] == 2**32 - 1:
            raise ValueError("Qdrant must fit N + 1 in a uint32")
        if rrf[1]: cfg["part"] = True
    if base == "mongreldb" and (rrf or var in ("lex", "stack", "stackrr")):
        with open(os.path.join(R, "results/frozen_config.json")) as f:
            frozen = json.load(f)
        cfg.setdefault("rrf", frozen["same_pipeline_rrf"])
        cfg["profile"] = "rrf" if rrf else var
        hybrid = True
    if base == "mongreldb" and var != "v1": cfg["bm25"] = True
    if var == "v1": cfg["v1"] = True
    if var == "notxn": cfg["notxn"] = True
    if var == "pinned": cfg["pinned"] = True
    if var == "part": cfg["part"] = True
    return CLS[base](ds, tag + base, users, hybrid, **cfg)

