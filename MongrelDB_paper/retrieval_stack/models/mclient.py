import socket, json
class MC:
    def __init__(self, port=58711): self.f = socket.create_connection(("127.0.0.1", port)).makefile("rwb")
    def __call__(self, **q):
        self.f.write(json.dumps(q).encode() + b"\n"); self.f.flush(); r = json.loads(self.f.readline())
        if "err" in r: raise RuntimeError(r["err"])
        return r
if __name__ == "__main__":
    c = MC(); info = c(op="info")
    for k, m in info["models"].items():
        for _ in range(2):
            if m["kind"] == "sparse":
                a = c(op="sparse", model=k, mode="query", texts=["how to invest in index funds"]); b = c(op="sparse", model=k, mode="doc", texts=["Index funds track a market index and have low fees."])
            else:
                a = c(op="rerank", model=k, query="how to invest in index funds", docs=["Buy an index fund through a broker.", "Cats sleep a lot."])
        print(k, (len(a["vecs"][0]), len(b["vecs"][0]), a["ms"]) if "vecs" in a else (a["scores"], a["ms"]))
