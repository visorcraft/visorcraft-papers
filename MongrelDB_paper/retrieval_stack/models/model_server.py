"""Local model inference service for the retrieval benchmark. Line-delimited JSON over TCP on 127.0.0.1.
Requests:
 {"op":"info"}
 {"op":"sparse","model":K,"mode":"query"|"doc","texts":[...],"max_terms":N|null} -> {"vecs":[[[id,w],...],...]}
 {"op":"encode_file","model":K,"src":txt.json,"n":N,"out":path,"max_terms_doc":N|null,"max_terms_query":N|null}
    src layout is docs, docs copy, queries. Writes the harness .sparse binary format (u32 count, then (u32 id, f32 w) pairs).
 {"op":"rerank","model":K,"query":str,"docs":[...]} -> {"scores":[...]}  raw logits
 {"op":"sparse","model":K,"mode":"doc","texts":[...],"cached":true} uses a persistent on-disk cache of document encodings (bulk ingest only). Query encoding and reranking are never cached.
 {"op":"rerank_batch","model":K,"pairs":[[q,d],...]} -> {"scores":[...]}
"""
import json, sys, os, time, socketserver, threading, struct
import numpy as np, torch
from sentence_transformers import SparseEncoder, CrossEncoder
ROOT = os.path.join(os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))), "retrieval_stack")
MAN = json.load(open(ROOT + "/models/manifest.json"))
DEV = os.environ.get("MS_DEVICE", "cuda")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 58711
lock = threading.Lock(); cache = {}
def model(k):
    if k not in cache:
        m = MAN[k]
        if m["kind"] == "sparse":
            x = SparseEncoder(m["path"], device=DEV); x.max_seq_length = 512
        else:
            x = CrossEncoder(m["path"], device=DEV, max_length=512, activation_fn=torch.nn.Identity())
        if DEV == "cuda": x.half()
        cache[k] = x
    return cache[k]
import pickle, hashlib
dcache = {}
def enc(k, mode, texts, mx=None):
    x = model(k); f = x.encode_query if mode == "query" else x.encode_document
    bs = 16 if k == "granite_sparse" else 64
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    for i in range(0, len(texts), 512):
        ids = order[i:i+512]
        t = f([texts[j] for j in ids], batch_size=bs, convert_to_sparse_tensor=False, show_progress_bar=False, max_active_dims=mx).float()
        t = t.cpu().numpy()
        for j, row in zip(ids, t):
            nz = np.nonzero(row)[0]
            out[j] = (nz.astype(np.uint32), row[nz].astype(np.float32))
    return out
def enc_cached(k, texts):
    fn = f"{ROOT}/models/doccache_{k}.pkl"
    if k not in dcache: dcache[k] = pickle.load(open(fn, "rb")) if os.path.exists(fn) else {}
    c = dcache[k]; h = [hashlib.sha256(t.encode()).digest() for t in texts]
    miss = list({a: t for a, t in zip(h, texts) if a not in c}.items())
    if miss:
        for (a, _), v in zip(miss, enc(k, "doc", [t for _, t in miss])): c[a] = v
        pickle.dump(c, open(fn + ".tmp", "wb")); os.replace(fn + ".tmp", fn)
    return [c[a] for a in h]
def pack(v):
    a = np.empty(len(v[0]), dtype=[("i", "<u4"), ("w", "<f4")]); a["i"], a["w"] = v
    return struct.pack("<I", len(a)) + a.tobytes()
def rr(k, pairs):
    return [float(s) for s in np.atleast_1d(model(k).predict([tuple(p) for p in pairs], batch_size=64, show_progress_bar=False, convert_to_numpy=True))]
def handle(q):
    op = q["op"]
    if op == "info": return dict(models=MAN, device=DEV)
    if op == "sparse":
        if q.get("cached") and q.get("mode") == "doc" and not q.get("max_terms"):
            return dict(vecs=[[[int(i), float(w)] for i, w in zip(*v)] for v in enc_cached(q["model"], q["texts"])])
        return dict(vecs=[[[int(i), float(w)] for i, w in zip(*v)] for v in enc(q["model"], q.get("mode", "query"), q["texts"], q.get("max_terms"))])
    if op == "encode_file":
        out = os.path.realpath(q["out"])
        if not out.startswith(ROOT + "/"): raise ValueError("out must be under " + ROOT)
        T = json.load(open(q["src"])); n = q["n"]
        d = b"".join(pack(v) for v in enc(q["model"], "doc", T[:n], q.get("max_terms_doc")))
        qq = b"".join(pack(v) for v in enc(q["model"], "query", T[2*n:], q.get("max_terms_query")))
        open(out, "wb").write(d + d + qq); return dict(ok=True)
    if op == "rerank": return dict(scores=rr(q["model"], [(q["query"], d) for d in q["docs"]]) if q["docs"] else [])
    if op == "rerank_batch": return dict(scores=rr(q["model"], q["pairs"]) if q["pairs"] else [])
    raise ValueError("bad op")
class H(socketserver.StreamRequestHandler):
    def handle(self):
        for line in self.rfile:
            try:
                q = json.loads(line)
                with lock:
                    t = time.perf_counter(); r = handle(q); r["ms"] = (time.perf_counter() - t) * 1e3
            except Exception as e:
                import traceback; traceback.print_exc(); r = dict(err=repr(e))
            self.wfile.write(json.dumps(r).encode() + b"\n"); self.wfile.flush()
class S(socketserver.ThreadingTCPServer):
    allow_reuse_address = True; daemon_threads = True; disable_nagle_algorithm = True
print("READY", PORT, DEV, flush=True)
S(("127.0.0.1", PORT), H).serve_forever()
