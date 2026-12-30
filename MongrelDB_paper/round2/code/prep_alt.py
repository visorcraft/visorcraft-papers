"""Second same-dimension model (all-MiniLM-L12-v2) for the identity test."""
import os, json, hashlib, numpy as np
from sentence_transformers import SentenceTransformer
R = os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))); D = R + "/round2/data"
N = json.load(open(D + "/meta.json"))[0]["docs"]
T = json.load(open(D + "/scifact.txt.json"))
idx = list(range(N)) + list(range(2 * N, len(T)))
m = SentenceTransformer("sentence-transformers/all-MiniLM-L12-v2", device="cuda", cache_folder=D + "/models")
V = m.encode([T[i] for i in idx], batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
A = np.fromfile(D + "/scifact.f32", np.float32).reshape(-1, 384)
import glob
def sha(p):
    h = hashlib.sha256()
    with open(glob.glob(p, recursive=True)[0], "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
a = sha(os.path.join(os.environ.get("MINILM_MODEL_DIR", os.path.join(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")), "models--sentence-transformers--all-MiniLM-L6-v2/snapshots/1110a243fdf4706b3f48f1d95db1a4f5529b4d41")), "model.safetensors"))
b = sha(D + "/models/**/model.safetensors")
np.ascontiguousarray(A[idx], np.float32).tofile(D + "/idA.f32"); np.ascontiguousarray(V, np.float32).tofile(D + "/idB.f32")
json.dump(dict(n=N, texts=[T[i] for i in idx], shaA=a, shaB=b), open(D + "/id.json", "w"))
print("ok", a, b, V.shape)

