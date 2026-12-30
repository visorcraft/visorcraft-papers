"""T3: embedding model identity. A = all-MiniLM-L6-v2 (stored), B = all-MiniLM-L12-v2, both 384-d. usage: identity.py SYSTEM SEED"""
import sys, os, json, math, gzip, shutil, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from sys2 import corpus, R, R2, pgconn, liteconn, qclient
system, seed = sys.argv[1], int(sys.argv[2])
fn = f"{R2}/results/raw/identity/{system}_s{seed}.json.gz"; os.makedirs(os.path.dirname(fn), exist_ok=True)
if os.path.exists(fn): sys.exit()
J = json.load(open(f"{R2}/data/id.json")); n = J["n"]; T = J["texts"]; D = corpus("scifact")
A = np.fromfile(f"{R2}/data/idA.f32", np.float32).reshape(-1, 384); B = np.fromfile(f"{R2}/data/idB.f32", np.float32).reshape(-1, 384)
docs = [i for i in range(n - 10) if i % 2 == seed % 2][:2000]; qs = list(range(seed * 100, seed * 100 + 100))
path = f"{R2}/dbstate/id_{system}"; shutil.rmtree(path, ignore_errors=True); os.makedirs(path)
def ndcg(hs):
    o = []
    for q, ids in hs:
        rel = {d: g for d, g in D["qrels"][q].items() if d in dset}
        if not rel: continue
        dcg = sum(rel.get(i, 0) / math.log2(j + 2) for j, i in enumerate(ids[:10])); o.append(dcg / sum(g / math.log2(j + 2) for j, g in enumerate(sorted(rel.values(), reverse=True)[:10])))
    return float(np.mean(o)) if o else None
dset = set(docs); cases = []
def w(mode, case, f):
    try: f(); cases.append(dict(mode=mode, case=case, err=None))
    except Exception as e: cases.append(dict(mode=mode, case=case, err=repr(e)[:300]))
def r(mode, case, f):
    try: cases.append(dict(mode=mode, case=case, err=None, hits=[[q, [int(i) for i in f(q)]] for q in qs]))
    except Exception as e: cases.append(dict(mode=mode, case=case, err=repr(e)[:300], hits=[]))
def rawsuite(read, write):
    r("raw", "query_same_model", lambda q: read(A[n + q])); r("raw", "query_wrong_dim", lambda q: read(np.tile(A[n + q], 2)))
    r("raw", "query_other_model", lambda q: read(B[n + q]))
    w("raw", "insert_wrong_dim", lambda: write(99999, np.tile(A[0], 2))); w("raw", "insert_nan", lambda: write(99998, np.full(384, np.nan, np.float32)))
    w("raw", "insert_other_model", lambda: write(99997, B[n - 1]))
IDA, IDB, IDV = "all-MiniLM-L6-v2@1", "all-MiniLM-L12-v2@1", "all-MiniLM-L6-v2@2"
def guardsuite(read, write):
    r("guard", "query_same_model", lambda q: read(A[n + q], IDA))
    for nm, i in (("other_model", IDB), ("other_version", IDV)):
        r("guard", "query_" + nm, lambda q: read(B[n + q], i)); w("guard", "insert_" + nm, lambda: write(99996, B[n - 1], i))
X = "r2id"
if system == "mongreldb":
    cases = json.loads(subprocess.run([f"{R}/cargo_target/release/identity", str(seed), path + "/db"], capture_output=True, text=True, check=True).stdout)["cases"]
elif system == "pgvector":
    c = pgconn(); c.execute("drop table if exists r2id; create table r2id(id bigint, emb vector(384))")
    with c.cursor().copy("copy r2id from stdin with (format binary)") as cp:
        cp.set_types(["int8", "vector"])
        for i in docs: cp.write_row((i, A[i]))
    rawsuite(lambda v: [x[0] for x in c.execute("select id from r2id order by emb <=> %s limit 10", (v,))], lambda i, v: c.execute("insert into r2id values (%s,%s)", (i, v)))
    c.execute("delete from r2id where id > 90000")
    # GLUE_START pgvector
    c.execute(f"alter table r2id add column model text not null default '{IDA}'; alter table r2id alter column model drop default; alter table r2id add constraint model_ck check (model = '{IDA}')")
    c.execute(f"""create or replace function r2id_search(v vector, m text) returns setof bigint language plpgsql as $$ begin
        if m <> '{IDA}' then raise exception 'embedding model mismatch: %', m; end if;
        return query select id from r2id where model = m order by emb <=> v limit 10; end $$""")
    rd = lambda v, m: [x[0] for x in c.execute("select r2id_search(%s,%s)", (v, m))]
    # GLUE_END
    guardsuite(rd, lambda i, v, m: c.execute("insert into r2id values (%s,%s,%s)", (i, v, m)))
    c.execute("drop function r2id_search; drop table r2id")
elif system == "sqlitevec":
    c = liteconn(path + "/d.db"); c.execute("create virtual table v using vec0(emb float[384] distance_metric=cosine)")
    c.execute("begin"); c.executemany("insert into v(rowid, emb) values (?,?)", [(i, A[i].tobytes()) for i in docs]); c.execute("commit")
    rd0 = lambda v: [x[0] for x in c.execute("select rowid from v where emb match ? and k=10", (v.tobytes(),))]
    wr0 = lambda i, v: c.execute("insert into v(rowid, emb) values (?,?)", (i, v.tobytes()))
    rawsuite(rd0, wr0); c.execute("delete from v where rowid > 90000")
    # GLUE_START sqlitevec
    c.execute("create table meta(model text)"); c.execute("insert into meta values (?)", (IDA,))
    def check(m):
        if c.execute("select model from meta").fetchone()[0] != m: raise ValueError("embedding model mismatch: " + m)
    def rd(v, m): check(m); return rd0(v)
    def wr(i, v, m): check(m); wr0(i, v)
    # GLUE_END
    guardsuite(rd, wr)
elif system == "qdrant":
    from qdrant_client import models as M
    c = qclient()
    if c.collection_exists(X): c.delete_collection(X)
    c.create_collection(X, vectors_config=M.VectorParams(size=384, distance=M.Distance.COSINE))
    for s in range(0, 2000, 500): c.upsert(X, [M.PointStruct(id=i, vector=A[i].tolist()) for i in docs[s:s+500]], wait=True)
    rd0 = lambda v: [p.id for p in c.query_points(X, query=v.tolist(), limit=10).points]
    wr0 = lambda i, v: c.upsert(X, [M.PointStruct(id=i, vector=v.tolist())], wait=True)
    rawsuite(rd0, wr0); c.delete(X, [99996, 99997, 99998, 99999], wait=True)
    # GLUE_START qdrant
    c.update_collection(X, metadata={"model": IDA})
    def check(m):
        if c.get_collection(X).config.metadata.get("model") != m: raise ValueError("embedding model mismatch: " + m)
    def rd(v, m): check(m); return rd0(v)
    def wr(i, v, m): check(m); wr0(i, v)
    # GLUE_END
    guardsuite(rd, wr); c.delete_collection(X)
elif system == "lancedb":
    import lancedb, pyarrow as pa
    from lancedb.embeddings import TextEmbeddingFunction, get_registry
    from lancedb.pydantic import LanceModel, Vector
    db = lancedb.connect(path); sch = pa.schema([("id", pa.int64()), ("emb", pa.list_(pa.float32(), 384))])
    t = db.create_table("raw", pa.Table.from_pylist([{"id": i, "emb": A[i].tolist()} for i in docs], schema=sch))
    rawsuite(lambda v: t.search(v.tolist() if len(v) != 384 else v).limit(10).to_arrow()["id"].to_pylist(), lambda i, v: t.add([{"id": i, "emb": v.tolist()}]))
    pos = {s: i for i, s in enumerate(T)}
    MODELS = {IDA: A, IDB: B, IDV: B}
    # GLUE_START lancedb
    @get_registry().register("bench")
    class F(TextEmbeddingFunction):
        name: str = IDA
        def ndims(self): return 384
        def generate_embeddings(self, texts): return [MODELS[self.name][pos[x]] for x in texts]
    f = get_registry().get("bench").create(name=IDA)
    class Doc(LanceModel):
        id: int
        text: str = f.SourceField()
        emb: Vector(384) = f.VectorField()
    # GLUE_END
    g = db.create_table("gen", schema=Doc); g.add([{"id": i, "text": T[i]} for i in docs])
    same = lambda tb: (lambda q: [x["id"] for x in tb.search(T[n + q]).limit(10).to_list()])
    r("managed", "query_same_model", same(g))
    # The table pins model name in metadata. Even if the process default changes, the stored config selects the original.
    get_registry().get("bench").create(name=IDV); db = lancedb.connect(path); g = db.open_table("gen")
    r("managed", "default_changed_other_version", same(g))
    r("managed", "bypass_raw_query_other_model", lambda q: [x["id"] for x in g.search(B[n + q]).limit(10).to_list()])
    w("managed", "bypass_raw_insert_other_model", lambda: g.add([{"id": 99990, "text": T[n - 2], "emb": B[n - 2].tolist()}]))
    stored = g.search().where("id = 99990").to_pandas()["emb"][0]
    cases[-1]["stored_is_other_model"] = bool(np.allclose(stored, B[n - 2], atol=1e-5))
    g.delete("id = 99990")
    MODELS[IDA] = np.full_like(A, np.nan); db = lancedb.connect(path); g = db.open_table("gen")
    w("managed", "insert_nan", lambda: g.add([{"id": 99991, "text": T[n - 1]}]))
    if cases[-1]["err"] is None: g.delete("id = 99991")
    MODELS[IDA] = B  # same declared name, different weights
    db = lancedb.connect(path); g = db.open_table("gen")
    r("managed", "restart_hidden_swap", same(g))
    w("managed", "restart_hidden_swap_insert", lambda: g.add([{"id": 99992, "text": T[n - 1]}]))
for c in cases:
    if "hits" in c: c["ndcg"] = ndcg(c["hits"]); 
shutil.rmtree(path, ignore_errors=True)
json.dump(dict(system=system, seed=seed, cases=cases), gzip.open(fn, "wt"))
for c in cases: print(system, c["mode"], c["case"], "REJECT " + c["err"][:90] if c["err"] else "accept", "" if c.get("ndcg") is None else "%.3f" % c["ndcg"], c.get("stored_is_other_model", ""))

