"""Build the Experiment 1 corpus from HotpotQA (distractor, validation split).
Each Wikipedia paragraph gives up to 4 content versions: full text, and three
overlapping sentence windows. Every version is embedded separately."""
import json, hashlib, sys, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, "code")
from embed import embed, REV
raw = "data/raw/hotpot_val.parquet"
rows = pq.read_table(raw).to_pylist()
seen, docs = set(), []
def uniq(t):
    h = " ".join(t.split()).lower()
    if h in seen: return False
    seen.add(h); return True
for r in rows:
    for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
        sents = [s.strip() for s in sents if s.strip()]
        if len(sents) < 3: continue
        body = " ".join(sents)
        if len(body) < 150: continue
        n = len(sents); h = max(2, (n + 1) // 2)
        vs = [f"{title}. {body}", f"{title}. {' '.join(sents[:h])}", f"{title}. {' '.join(sents[n-h:])}", f"{title}. {' '.join(sents[1:])}"]
        if len(set(vs)) < 4 or " ".join(vs[0].split()).lower() in seen: continue
        if any(" ".join(v.split()).lower() in seen for v in vs): continue
        for v in vs: uniq(v)
        docs.append(vs)
rng = np.random.default_rng(0)
order = rng.permutation(len(docs))
NDOC = 34000
docs = [docs[i] for i in order[:NDOC]]
qs = [rows[i]["question"] for i in rng.permutation(len(rows))[:2000]]
texts = [t for d in docs for t in d] + qs
v = embed(texts)
# drop exact duplicate vectors across versions is unnecessary; note in scoring we use tie tolerance
v.tofile("data/exp1.f32")
with open("data/exp1_texts.jsonl", "w") as f:
    for t in texts: f.write(json.dumps(t) + "\n")
# neighborhoods used to form multi-row commits: 4 nearest docs by cosine for candidate anchors
import torch
B = torch.tensor(v[:NDOC*4:4]).cuda() if torch.cuda.is_available() else torch.tensor(v[:NDOC*4:4])
nb = []
for i in range(0, NDOC, 1024):
    nb.append((B[i:i+1024] @ B.T).topk(12, dim=1).indices.cpu().numpy())
np.save("data/exp1_nb.npy", np.concatenate(nb).astype(np.int32))
meta = dict(source="hotpotqa/hotpot_qa distractor validation-00000-of-00001.parquet",
    source_sha256=hashlib.sha256(open(raw,"rb").read()).hexdigest(),
    embedding_model="sentence-transformers/all-MiniLM-L6-v2", embedding_revision=REV, dim=384, normalized=True,
    n_docs=NDOC, versions_per_doc=4, n_queries=len(qs), query_offset=NDOC*4, n_candidates=len(order),
    vectors_sha256=hashlib.sha256(open("data/exp1.f32","rb").read()).hexdigest())
json.dump(meta, open("data/exp1_meta.json","w"), indent=1); print(meta)

