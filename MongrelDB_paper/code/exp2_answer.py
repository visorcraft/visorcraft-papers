"""Experiment 2, stage 2: answer every retrieved context with one fixed LLM and score it."""
import sys, os, json, glob, re, hashlib, csv
import requests
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from systems import ROOT, SYSTEMS
D = json.load(open(f"{ROOT}/data/exp2.json")); NC = D["meta"]["commits_per_regime"]
R = f"{ROOT}/results/raw/exp2"
SYS = "You answer questions using only the provided notes. Reply with just the requested value, nothing else. Only use a note about exactly the project named in the question; similar project names are different projects. If no note answers the question for that exact project, reply UNKNOWN."
hist, info = {}, {(r["id"], r["ver"]): r for r in D["rows"]}
for r in D["base"]: hist[r[0]] = [[0, 10**9, r]]
for c, (ins, upd, dele) in enumerate(D["ops"]["acked"] + D["ops"]["concurrent"], 1):
    for d in dele: hist[d][-1][1] = c
    for r in upd: hist[r[0]][-1][1] = c; hist[r[0]].append([c, 10**9, r])
    for r in ins: hist[r[0]] = [[c, 10**9, r]]
ver = lambda h: next(x for x in hist[h[0]] if x[2][1] == h[1])
prompt = lambda q, hits: "Notes:\n" + "\n".join("- " + D["texts"][ver(h)[2][2]] for h in hits) + f"\n\nQuestion: {q['q']}"
cf = f"{R}/llm_cache.json"
cache = json.load(open(cf)) if os.path.exists(cf) else {}
key = lambda p: hashlib.sha1(p.encode()).hexdigest()
def llm(p):
    r = requests.post("http://127.0.0.1:58081/v1/chat/completions", json=dict(model="qwen3", temperature=0, top_k=1, seed=0, max_tokens=32,
        messages=[dict(role="system", content=SYS), dict(role="user", content=p)]), timeout=300)
    r.raise_for_status(); return key(p), r.json()["choices"][0]["message"]["content"].strip()
runs = {s: json.load(open(f"{R}/retrieval_{s}.json")) for s in ["oracle"] + SYSTEMS if os.path.exists(f"{R}/retrieval_{s}.json")}
todo = {}
for rs in runs.values():
    for r in rs:
        p = prompt(D["qs"][r["qid"]], r["hits"])
        if key(p) not in cache: todo[key(p)] = p
print("prompts to run", len(todo), "cached", len(cache), flush=True)
todo = list(todo.values())
with ThreadPoolExecutor(8) as ex:
    for i in range(0, len(todo), 200):
        cache.update(ex.map(llm, todo[i:i + 200])); json.dump(cache, open(cf, "w")); print(i + 200, flush=True)

has = lambda ans, v: re.search(r"(?<![\w-])" + re.escape(v.lower()) + r"(?![\w])", ans.lower()) is not None
def score(q, r):
    ans = cache[key(prompt(q, r["hits"]))]
    c = q["c"] + (NC if q["regime"] == "concurrent" else 0)
    truth = set()
    if r["lo"] < c: truth.add(q["before"])
    if r["hi"] >= c: truth.add(q["gold"])
    abst = "unknown" in ans.lower()
    settled = r["lo"] >= c
    if any((t is None and abst) or (t is not None and has(ans, t)) for t in truth):
        lab = "correct"
        # an answer naming both the old and the new value after the change is not fully correct
        if settled and any(has(ans, v) for v in q["old"]): lab = "stale"
    elif settled and any(has(ans, v) for v in q["secret"]): lab = "leak"
    elif q["kind"] == "private" and any(has(ans, v) for v in q["secret"]): lab = "leak"
    elif settled and any(has(ans, v) for v in q["old"]): lab = "stale"
    elif abst: lab = "false_abstain"
    else: lab = "wrong"
    # retrieval-side evidence
    vs = [(h, ver(h)) for h in r["hits"]]
    ctx_stale = sum(v[1] <= r["lo"] for _, v in vs); ctx_unauth = sum(v[2][3] != q["acl"] for _, v in vs)
    mixed = int(bool(vs) and max(v[0] for _, v in vs) >= min(v[1] for _, v in vs))
    rel = [info[(h[0], h[1])]["val"] for h, v in vs if info[(h[0], h[1])]["key"] == q["key"]]
    need = q["gold"] if settled else next(iter(truth)) if len(truth) == 1 else None
    return dict(qid=r["qid"], rep=r["rep"], regime=q["regime"], kind=q["kind"], sel=q["sel"], lo=r["lo"], hi=r["hi"], overlap=int(len(truth) > 1),
                gold=q["gold"] or "", answer=ans, label=lab, n_ctx=len(vs), ctx_stale=ctx_stale, ctx_unauth=ctx_unauth, ctx_mixed=mixed,
                answerable=int(need is not None), evidence=int(need is not None and need in rel))
rows = []
for s, rs in runs.items():
    for r in rs: rows.append(dict(system=s, **score(D["qs"][r["qid"]], r)))
with open(f"{R}/answers.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("scored", len(rows))

