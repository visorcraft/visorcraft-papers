import numpy as np, torch
from sentence_transformers import SentenceTransformer
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
import os as _os
_HF_CACHE = _os.environ.get("HF_HUB_CACHE", _os.path.expanduser("~/.cache/huggingface/hub"))
PATH = _os.environ.get("MINILM_MODEL_DIR", _os.path.join(_HF_CACHE, f"models--sentence-transformers--all-MiniLM-L6-v2/snapshots/{REV}"))
_m = None
def embed(texts):
    global _m
    if _m is None:
        _m = SentenceTransformer(PATH, device="cuda" if torch.cuda.is_available() else "cpu")
    v = _m.encode(texts, batch_size=256, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return np.ascontiguousarray(v, dtype=np.float32)

