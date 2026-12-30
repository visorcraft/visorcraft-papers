"""Experiment 2 extras: comparable post-ack subset of the concurrent regime and paired sign tests in the acked regime."""
import pandas as pd, json
from math import comb
A = pd.read_csv("results/raw/exp2/answers.csv", keep_default_na=False)
P = A[(A.regime == "concurrent") & (A.rep == 2)]
t = P.groupby("system").label.value_counts().unstack(fill_value=0); t["n"] = P.groupby("system").size(); t["correct_pct"] = (100 * t.correct / t.n).round(2)
t.to_csv("results/exp2_concurrent_post_ack.csv"); print(t)
M = A[A.regime == "acked"].assign(ok=lambda x: x.label == "correct").pivot(index="qid", columns="system", values="ok")
res = {}
for s in M.columns:
    if s == "mongreldb": continue
    w, l = int((M.mongreldb & ~M[s]).sum()), int((~M.mongreldb & M[s]).sum()); n = w + l
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2**n) if n else 1.0
    res[s] = dict(mongrel_only_correct=w, other_only_correct=l, sign_test_p=round(p, 4))
json.dump(res, open("results/exp2_paired_tests.json", "w"), indent=1); print(res)
print(A[(A.ctx_unauth > 0)].to_string())

