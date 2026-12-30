import json, os
from huggingface_hub import snapshot_download, HfApi
_BENCH_ROOT = os.environ.get("MONGRELDB_BENCH_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
ids = {"os_v2":"opensearch-project/opensearch-neural-sparse-encoding-v2-distill","os_doc_v2":"opensearch-project/opensearch-neural-sparse-encoding-doc-v2-distill","granite_sparse":"ibm-granite/granite-embedding-30m-sparse","ce_minilm6":"cross-encoder/ms-marco-MiniLM-L6-v2","ce_minilm12":"cross-encoder/ms-marco-MiniLM-L12-v2","ce_bge_base":"BAAI/bge-reranker-base"}
api = HfApi(); out = {}
for k,i in ids.items():
    info = api.model_info(i)
    p = snapshot_download(i, revision=info.sha, cache_dir=os.path.join(_BENCH_ROOT, "retrieval_stack/models/hf"), ignore_patterns=["onnx/*","openvino/*","*.onnx","*.bin","*.msgpack","*.h5","*.ot"])
    out[k] = dict(id=i, revision=info.sha, path=p, license=info.card_data.get("license"), kind="rerank" if k.startswith("ce") else "sparse")
json.dump(out, open(os.path.join(_BENCH_ROOT, "retrieval_stack/models/manifest.json"),"w"), indent=1)
print("FETCH_DONE")
