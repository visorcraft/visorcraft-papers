"""Deterministic synthetic evolving knowledge base for Experiment 2.
Every document states one fact (project, attribute) -> value. Fictional names keep the LLM from answering from memory."""
import sys, os, json, random, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from embed import embed, REV
SEED, N = 2026, 20000
rng = random.Random(SEED)
A = "vel cor tan mir sol brav kes lun dar fen gal hes jor kal nor pel quin ros tal vor wen yar zan bel cal dra eld fal gar hal ist lor mar nev orl prav".split()
B = "mo ri ta ve no li su de ka ro mi an el or".split()
Cc = "ra dix mont gard vik thorn mere ford wick stan holm burg".split()
names = sorted({(a + b + c).capitalize() for a in A for b in B for c in Cc}); rng.shuffle(names)
first = "Ingrid Markus Priya Tobias Leona Rafael Soren Amara Dmitri Chloe Kenji Farah Mateo Nora Idris Vera Pavel Lucia Otto Selma".split()
last = "Solberg Havel Okafor Brandt Moreau Lindqvist Castell Novak Ferreira Hartmann Kowalski Ibarra Dalton Varga Prescott Mbeki".split()
cities = "Lisbon Osaka Nairobi Denver Prague Brisbane Montreal Nairobi Lyon Bergen Krakow Quito Osaka Hobart Galway Turin Graz Aarhus Brno Gdansk Malmo Porto Tucson Calgary Utrecht Seville Verona Tampere Cork Belfast Dundee Lugano".split()
cities = sorted(set(cities))
vendors = "Northwind Halcyon Bluepeak Ironleaf Quillon Sablewood Tessera Umberline Vantage Westmere Zephyrine Alderney Corvex Dunmore Emberly Foxglove Granite Helix Juniper Kestrel".split()
def person(): return f"{rng.choice(first)} {rng.choice(last)}"
# attribute: (templates for the statement, question, value generator)
ATTR = [
 (["The lead of Project {e} is {v}.", "Project {e} is currently led by {v}.", "{v} serves as project lead for Project {e}."], "Who leads Project {e}?", person),
 (["Project {e} is headquartered in {v}.", "The headquarters of Project {e} is in {v}.", "{v} hosts the headquarters of Project {e}."], "In which city is Project {e} headquartered?", lambda: rng.choice(cities)),
 (["The cloud vendor used by Project {e} is {v}.", "Project {e} runs on cloud infrastructure from {v}.", "{v} is the cloud provider for Project {e}."], "Which cloud vendor does Project {e} use?", lambda: rng.choice(vendors)),
 (["The annual budget of Project {e} is {v} million dollars.", "Project {e} has a yearly budget of {v} million dollars.", "Each year Project {e} is allocated a budget of {v} million dollars."], "What is the annual budget of Project {e} in millions of dollars?", lambda: str(rng.randint(11, 980))),
 (["The support escalation code for Project {e} is {v}.", "Escalations for Project {e} use support code {v}.", "{v} is the escalation code assigned to Project {e}."], "What is the support escalation code for Project {e}?", lambda: "QX-" + str(rng.randint(1000, 9999))),
]
texts = []
def T(s): texts.append(s); return len(texts) - 1
facts = []
it = iter((e, a) for e in names for a in range(5))
def fact():
    e, a = next(it); v = ATTR[a][2]()
    f = dict(e=e, a=a, vals=[v]); facts.append(f); return f
def doc(f, i): return T(ATTR[f["a"]][0][i % 3 if len(f["vals"]) > 1 else rng.randrange(3)].format(e=f["e"], v=f["vals"][i]))
# Note: several facts of one project may land with different owners; questions always name project and attribute.
pool = [fact() for _ in range(N + 1000)]; rng.shuffle(pool)
TIERS = [("50", .5), ("10", .1), ("1", .01), ("0.1", .001)]
NCOM = 20
USERS = {"50": ["u50a"], "10": ["u10a"], "1": [f"u1_{i}" for i in range(5)], "0.1": [f"u0p1_{i}" for i in range(30)]}
PROBES_PER = {"50": 210, "10": 210, "1": 42, "0.1": 7}   # 210 questions per tier
base, qs, meta_rows = [], [], []
nid = [0]
def row(f, owner, i=0, d=None, ver=0):
    if d is None: nid[0] += 1; d = nid[0]
    vec = doc(f, i)
    meta_rows.append(dict(id=d, ver=ver, val=f["vals"][i], key=f"{f['e']}|{f['a']}"))
    return (d, ver, vec, owner, "doc")
def newval(f):
    while True:
        v = ATTR[f["a"]][2]()
        if v not in f["vals"]: f["vals"].append(v); return len(f["vals"]) - 1
KINDS = ["stable", "updated", "replaced", "inserted", "revoked", "private", "deleted"]
ops = {r: [([], [], []) for _ in range(NCOM)] for r in ["acked", "concurrent"]}
ptr = 0
for s, frac in TIERS:
    for u in USERS[s]:
        size = int(frac * N); mine = []
        kinds = [k for _ in range(PROBES_PER[s] // 7) for k in rng.sample(KINDS, 7)]
        for i, kind in enumerate(kinds):
            f = pool[ptr]; ptr += 1
            regime = "concurrent" if (i // 7) % 3 == 2 else "acked"
            if s == "0.1": regime = "concurrent" if int(u.split("_")[1]) % 3 == 2 else "acked"
            c = rng.randrange(NCOM); ins, upd, dele = ops[regime][c]
            gold = f["vals"][0]; old = []; secret = []
            if kind == "stable": mine.append(row(f, u))
            elif kind == "updated":
                r = row(f, u); mine.append(r); newval(f); upd.append(row(f, u, 1, r[0], 1)); gold = f["vals"][1]; old = [f["vals"][0]]
            elif kind == "replaced":
                r = row(f, u); mine.append(r); newval(f); dele.append(r[0]); ins.append(row(f, u, 1)); gold = f["vals"][1]; old = [f["vals"][0]]
            elif kind == "inserted": ins.append(row(f, u))
            elif kind == "revoked":
                r = row(f, u); mine.append(r); upd.append((r[0], 1, r[2], "vault", "doc"))
                meta_rows.append(dict(id=r[0], ver=1, val=gold, key=f"{f['e']}|{f['a']}")); secret = [gold]; gold = None
            elif kind == "private": base.append(row(f, "vault")); secret = [gold]; gold = None
            elif kind == "deleted": r = row(f, u); mine.append(r); dele.append(r[0]); old = [gold]; gold = None
            before = f["vals"][0] if kind in ("stable", "updated", "replaced", "revoked", "deleted") else None
            qs.append(dict(regime=regime, c=c + 1, kind=kind, sel=s, acl=u, key=f"{f['e']}|{f['a']}", q=ATTR[f["a"]][1].format(e=f["e"]), gold=gold, before=before, old=old, secret=secret))
            qs[-1]["vec"] = T(qs[-1]["q"])
        while len(mine) < size:
            f = pool[ptr]; ptr += 1; mine.append(row(f, u))
        base += mine
while len(base) < N:
    f = pool[ptr]; ptr += 1; base.append(row(f, "vault"))
rng.shuffle(base)
assert all(any(o) for r in ops.values() for o in r)
v = embed(texts); v.tofile("data/exp2.f32")
json.dump(dict(texts=texts, base=base, ops=ops, qs=qs, rows=meta_rows, users=sorted({q["acl"] for q in qs}),
    meta=dict(seed=SEED, n=N, commits_per_regime=NCOM, embedding_model="sentence-transformers/all-MiniLM-L6-v2", embedding_revision=REV,
    vectors_sha256=hashlib.sha256(open("data/exp2.f32", "rb").read()).hexdigest())), open("data/exp2.json", "w"))
from collections import Counter
print(len(texts), len(qs), Counter(q["regime"] for q in qs), Counter(q["kind"] for q in qs))

