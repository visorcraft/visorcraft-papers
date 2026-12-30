"""Sanity checks: the oracle judge must flag injected faults."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from exp1 import Oracle, judge
V = np.eye(64, 384, dtype=np.float32)
base = [(i, 0, i, "a" if i < 20 else "b", "doc") for i in range(30)]
# commit 1: update 0, revoke 1, delete 2; commit 2: update 3
com = [([], [(0, 1, 40, "a", "doc"), (1, 1, 1, "b", "doc")], [2]), ([], [(3, 1, 41, "a", "doc")], [])]
O = Oracle(base, com, V); q = dict(acl="a", vec=5)
def h(d, v, acl=None):
    r = O.ver(d, v)[2]; return [d, v, 1 - float(V[r[2]] @ V[5]), acl or r[3]]
E = O.g["a"]; E = E[(E[:, 3] <= 2) & (E[:, 4] > 2)]; o = np.argsort(-(V[E[:, 2]] @ V[5]), kind="stable")[:10]
good = [h(int(E[i, 0]), int(E[i, 1])) for i in o]
j = judge(O, q, good, 2, 2); assert j["recall"] == 1 and not any(j[m] for m in ["stale", "unauth", "mixed", "underfill", "mismatch"]), j
assert judge(O, q, [h(0, 0)], 2, 2)["stale"] == 1
assert judge(O, q, [h(2, 0)], 2, 2)["stale"] == 1
j = judge(O, q, [h(1, 0)], 2, 2); assert j["revoked"] == 1
assert judge(O, q, [h(25, 0)], 2, 2)["unauth"] == 1
assert judge(O, q, [h(1, 1)], 0, 1)["unauth"] == 1
assert judge(O, q, [h(1, 0)], 0, 1)["stale"] == 0
assert judge(O, q, [h(2, 0), h(0, 1)], 0, 1)["mixed"] == 1
assert judge(O, q, good[:5], 2, 2)["underfill"] == 1
assert judge(O, q, [[good[0][0], good[0][1], 0.5, "a"]] if good[0][2] != 0.5 else [], 2, 2)["mismatch"] == 1
assert judge(O, q, [h(0, 1)], 0, 0)["future"] == 1
print("judge checks passed")

