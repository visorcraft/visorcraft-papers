"""Adapters with one interface for the five systems.
Row = (id:int, ver:int, vec:int, acl:str, attr:str). Vectors live in a shared float32 matrix.
search() returns ([(id, ver, dist)], info)."""
import os, json, socket, subprocess, threading, shutil, time, sqlite3, datetime, itertools
import numpy as np

ROOT = __import__("os").environ.get("FV_ROOT", __import__("os").path.join(__import__("os").environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), "fixes_verify_pass2"))
M_HNSW, EFC, EFS = 16, 100, 100
SYSTEMS = ["mongreldb", "pgvector", "lancedb", "qdrant", "sqlitevec"]

class Base:
    def __init__(self, name, vecfile, users, cfg=None):
        self.name, self.vecfile, self.users, self.cfg = name, vecfile, list(users), cfg or {}
        self.V = np.fromfile(vecfile, dtype=np.float32).reshape(-1, 384)
        self.dir = f"{ROOT}/dbstate/{name}"
        shutil.rmtree(self.dir, ignore_errors=True); os.makedirs(self.dir)
        self.tl = threading.local(); self.conns = []; self.lock = threading.Lock()
    def conn(self, key="c"):
        k = (key,)
        d = self.tl.__dict__
        if k not in d:
            d[k] = self.open(key)
            with self.lock: self.conns.append(d[k])
        return d[k]

class Mongrel(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.log = open(f"{self.dir}/adapter.log", "w")
        self.p = subprocess.Popen([f"{ROOT}/cargo_target/release/mdb_adapter", f"{self.dir}/db", self.vecfile, "384", str(self.port),
            str(EFS), str(EFC), ",".join(self.users), self.cfg.get("mode", "both")], stdout=subprocess.PIPE, stderr=self.log, text=True)
        if self.p.stdout.readline().strip() != "READY": raise RuntimeError(open(f"{self.dir}/adapter.log").read())
    def open(self, key):
        s = socket.create_connection(("127.0.0.1", self.port)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s.makefile("rwb")
    def rpc(self, q):
        f = self.conn(); f.write(json.dumps(q).encode() + b"\n"); f.flush()
        r = json.loads(f.readline())
        if "err" in r: raise RuntimeError(r["err"])
        return r
    def load(self, rows): return self.rpc({"op": "load", "rows": rows})["epoch"]
    def write(self, ins, upd, dels): return self.rpc({"op": "write", "put": ins, "upd": upd, "del": dels})["epoch"]
    def search(self, acl, vec, k, attr=None):
        r = self.rpc({"op": "search", "acl": acl, "vec": vec, "k": k, "attr": attr})
        return r["hits"], {"snap": r["epoch"], "us": r["us"]}
    def close(self):
        if self.p.poll() is None:
            self.p.terminate(); self.p.wait()
        shutil.copy(f"{self.dir}/adapter.log", f"{ROOT}/logs/adapter_last.log"); self.log.close(); shutil.rmtree(self.dir, ignore_errors=True)

class Pg(Base):
    DSN = "host=127.0.0.1 port=55440 user=postgres dbname=postgres"
    def _c(self):
        import psycopg
        from pgvector.psycopg import register_vector
        c = psycopg.connect(self.DSN, autocommit=True); register_vector(c); return c
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.w = self._c(); self.t = "t_" + self.name
        self.w.execute(f"drop table if exists {self.t}")
        self.w.execute(f"create table {self.t}(id bigint primary key, ver bigint not null, acl text not null, attr text not null, emb vector(384) not null)")
    def args(self, r): return (r[0], r[1], r[3], r[4], self.V[r[2]])
    def load(self, rows):
        w, t = self.w, self.t
        with w.cursor().copy(f"copy {t} from stdin with (format binary)") as cp:
            cp.set_types(["int8", "int8", "text", "text", "vector"])
            for r in rows: cp.write_row(self.args(r))
        w.execute(f"create index on {t} using hnsw (emb vector_cosine_ops) with (m={M_HNSW}, ef_construction={EFC})")
        w.execute(f"create index on {t}(acl, attr)")
        w.execute(f"alter table {t} enable row level security")
        w.execute("do $$ begin if not exists (select from pg_roles where rolname='mdb_reader') then create role mdb_reader; end if; end $$")
        w.execute(f"grant select on {t} to mdb_reader")
        w.execute(f"create policy acl on {t} for select to mdb_reader using (acl = current_setting('app.acl'))")
        w.execute(f"analyze {t}")
    def write(self, ins, upd, dels):
        up = list(ins) + list(upd)
        with self.w.transaction(), self.w.cursor() as cur:
            if up: cur.executemany(f"insert into {self.t} values (%s,%s,%s,%s,%s) on conflict (id) do update set ver=excluded.ver, acl=excluded.acl, attr=excluded.attr, emb=excluded.emb", [self.args(r) for r in up])
            if dels: cur.execute(f"delete from {self.t} where id = any(%s)", (list(dels),))
    def open(self, acl):
        c = self._c()
        c.execute("select set_config('app.acl', %s, false)", (acl,))
        c.execute(f"set hnsw.ef_search={EFS}")
        c.execute("set role mdb_reader"); return c
    def sql(self, acl, vec, k, attr=None):
        conds, a = [], [self.V[vec]]
        if self.cfg.get("mode", "both") == "both": conds.append("acl = %s"); a.append(acl)
        if attr: conds.append("attr = %s"); a.append(attr)
        where = (" where " + " and ".join(conds)) if conds else ""
        return f"select id, ver, emb <=> %s as d, acl from {self.t}{where} order by d limit %s", a + [k]
    def search(self, acl, vec, k, attr=None):
        if len(self.users) > 16:   # one connection per thread, switching the caller on demand (Experiment 2)
            c = self.conn("")
            if getattr(self.tl, "who", None) != acl:
                c.execute("select set_config('app.acl', %s, false)", (acl,)); self.tl.who = acl
        else: c = self.conn(acl)
        q, a = self.sql(acl, vec, k, attr)
        return [list(r) for r in c.execute(q, a).fetchall()], {}
    def close(self):
        for c in self.conns: c.close()
        self.w.execute(f"drop table if exists {self.t}"); self.w.close(); shutil.rmtree(self.dir, ignore_errors=True)

class Lance(Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        import lancedb, pyarrow as pa
        self.pa = pa
        self.schema = pa.schema([("id", pa.int64()), ("ver", pa.int64()), ("acl", pa.string()), ("attr", pa.string()), ("emb", pa.list_(pa.float32(), 384))])
        self.db = lancedb.connect(self.dir, read_consistency_interval=datetime.timedelta(0))
    def arrow(self, rows):
        pa = self.pa; rows = list(rows)
        v = pa.FixedSizeListArray.from_arrays(pa.array(self.V[[r[2] for r in rows]].ravel()), 384)
        return pa.table({"id": [r[0] for r in rows], "ver": [r[1] for r in rows], "acl": [r[3] for r in rows], "attr": [r[4] for r in rows], "emb": v}, schema=self.schema)
    def load(self, rows):
        from lancedb.index import HnswFlat, Bitmap, BTree
        self.t = self.db.create_table("docs", self.arrow(rows))
        self.t.create_index("emb", config=HnswFlat(distance_type="cosine", num_partitions=1, m=M_HNSW, ef_construction=EFC))
        self.t.create_index("id", config=BTree()); self.t.create_index("acl", config=Bitmap())
        return self.t.version
    def write(self, ins, upd, dels):
        up = list(ins) + list(upd); cond = "id in (" + ",".join(map(str, dels)) + ")"
        if up:
            b = self.t.merge_insert("id").when_matched_update_all().when_not_matched_insert_all()
            if dels: b = b.when_not_matched_by_source_delete(cond)
            b.execute(self.arrow(up))
        elif dels: self.t.delete(cond)
    def open(self, key): return self.db.open_table("docs")
    def search(self, acl, vec, k, attr=None):
        w = f"acl = '{acl}'" + (f" and attr = '{attr}'" if attr else "")
        r = self.conn().search(self.V[vec]).distance_type("cosine").where(w, prefilter=True).ef(EFS).select(["id", "ver", "_distance", "acl"]).limit(k).to_arrow().to_pydict()
        return [list(x) for x in zip(r["id"], r["ver"], r["_distance"], r["acl"])], {}
    def close(self):
        self.conns.clear(); self.t = None; self.db = None; shutil.rmtree(self.dir, ignore_errors=True)

class Qdrant(Base):
    def open(self, key):
        from qdrant_client import QdrantClient
        return QdrantClient(host="127.0.0.1", port=56433, grpc_port=56434, prefer_grpc=True, timeout=120, check_compatibility=False)
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        from qdrant_client import models as m
        self.m = m; self.w = self.open("w"); self.c = self.name
        if self.w.collection_exists(self.c): self.w.delete_collection(self.c)
        self.default = self.cfg.get("mode") == "default"
        opt = None if self.default else m.OptimizersConfigDiff(indexing_threshold=2000, default_segment_number=2)
        self.w.create_collection(self.c, vectors_config=m.VectorParams(size=384, distance=m.Distance.COSINE),
            hnsw_config=m.HnswConfigDiff(m=M_HNSW, ef_construct=EFC), optimizers_config=opt)
        self.w.create_payload_index(self.c, "acl", m.PayloadSchemaType.KEYWORD, wait=True)
    def pts(self, rows):
        return [self.m.PointStruct(id=r[0], vector=self.V[r[2]].tolist(), payload={"ver": r[1], "acl": r[3], "attr": r[4]}) for r in rows]
    def load(self, rows):
        for i in range(0, len(rows), 1000): self.w.upsert(self.c, self.pts(rows[i:i+1000]), wait=True)
        for _ in range(300):
            time.sleep(1); i = self.w.get_collection(self.c)
            if str(getattr(i.status, "value", i.status)) == "green" and (self.default or (i.indexed_vectors_count or 0) > 0.8 * len(rows)): break
        self.info = {"indexed": i.indexed_vectors_count, "points": i.points_count, "segments": i.segments_count}
    def write(self, ins, upd, dels):
        m = self.m; ops = []; up = list(ins) + list(upd)
        if up: ops.append(m.UpsertOperation(upsert=m.PointsList(points=self.pts(up))))
        if dels: ops.append(m.DeleteOperation(delete=m.PointIdsList(points=list(dels))))
        self.w.batch_update_points(self.c, ops, wait=True)
    def search(self, acl, vec, k, attr=None):
        m = self.m; f = [m.FieldCondition(key="acl", match=m.MatchValue(value=acl))]
        if attr: f.append(m.FieldCondition(key="attr", match=m.MatchValue(value=attr)))
        r = self.conn().query_points(self.c, query=self.V[vec].tolist(), query_filter=m.Filter(must=f), limit=k,
            search_params=m.SearchParams(hnsw_ef=EFS), with_payload=["ver", "acl"]).points
        return [[p.id, p.payload["ver"], 1 - p.score, p.payload["acl"]] for p in r], {}
    def close(self):
        for c in self.conns: c.close()
        self.w.delete_collection(self.c); self.w.close(); shutil.rmtree(self.dir, ignore_errors=True)

class SqliteVec(Base):
    def open(self, key):
        import sqlite_vec
        c = sqlite3.connect(f"{self.dir}/db.sqlite", isolation_level=None, check_same_thread=False, timeout=60)
        c.enable_load_extension(True); sqlite_vec.load(c); c.enable_load_extension(False); return c
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.w = self.open("w"); self.w.execute("pragma journal_mode=wal")
        self.w.execute("create virtual table docs using vec0(emb float[384] distance_metric=cosine, acl text, attr text, +ver integer)")
    def args(self, r): return (r[0], self.V[r[2]].tobytes(), r[3], r[4], r[1])
    def load(self, rows): self.write(rows, [], [])
    def write(self, ins, upd, dels):
        w = self.w; w.execute("begin immediate")
        w.executemany("delete from docs where rowid=?", [(d,) for d in dels] + [(r[0],) for r in upd])
        w.executemany("insert into docs(rowid, emb, acl, attr, ver) values (?,?,?,?,?)", [self.args(r) for r in itertools.chain(ins, upd)])
        w.execute("commit")
    def search(self, acl, vec, k, attr=None):
        extra = " and attr = ?" if attr else ""
        r = self.conn().execute(f"select rowid, ver, distance, acl from docs where emb match ? and k = ? and acl = ?{extra} order by distance",
            [self.V[vec].tobytes(), k, acl] + ([attr] if attr else [])).fetchall()
        return [list(x) for x in r], {}
    def close(self):
        for c in self.conns: c.close()
        self.w.close(); shutil.rmtree(self.dir, ignore_errors=True)

CLS = dict(mongreldb=Mongrel, pgvector=Pg, lancedb=Lance, qdrant=Qdrant, sqlitevec=SqliteVec)

