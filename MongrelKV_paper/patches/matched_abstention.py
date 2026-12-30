#!/usr/bin/env python3
"""UNTESTED ON REAL TRACES. Matched-abstention analysis for step 6 (Q minus T).

Standalone; needs no change to the mindfall repo. collect_results.py imports it.
Standalone use:
    python3 patches/matched_abstention.py --out-root "$OUT_ROOT"

All quantities use answerable (non _abs) questions with valid verdicts in both arms.
"Refused" is the evaluator's fixed matcher flag score.pred_abstained.

1. neither_refused: Q - T accuracy where neither arm refused (this fills the table cell).
   It conditions on an outcome of the treatment, so report it as descriptive.
2. equal_abstention: the arm with fewer refusals is made to refuse k extra questions that
   it answered, so both arms refuse equally often. Traces have no confidence scores, so
   which k questions would be dropped is unknown. We report bounds over all choices,
   assuming an extra refusal earns no credit:
     lower = as many extra refusals as possible in Q fall on correct answers (worst for Q)
     upper = as few as possible                        (best for Q; mirrored if T refuses less)
"""
import argparse, collections, json, os, random, sys
from pathlib import Path


def _boot(pairs, nb, seed=42):
    st = collections.defaultdict(list)
    for s, d in pairs:
        st[s].append(d)
    strata = [st[k] for k in sorted(st)]
    n = len(pairs)
    rng = random.Random(seed)
    ds = []
    for _ in range(nb):
        acc = 0.0
        for s in strata:
            m = len(s)
            for _j in range(m):
                acc += s[rng.randrange(m)]
        ds.append(acc / n)
    ds.sort()
    return {"n": n, "delta": sum(d for _, d in pairs) / n, "lo": ds[int(0.025 * nb)], "hi": ds[min(nb - 1, int(0.975 * nb))]}


def analyze(A, B, n_boot=10000):
    qs = [q for q in sorted(A) if q in B and not A[q]["abs"] and A[q]["y"] is not None and B[q]["y"] is not None]
    n = len(qs)
    keep = [(A[q]["qtype"], A[q]["y"] - B[q]["y"]) for q in qs if not A[q]["refused"] and not B[q]["refused"]]
    nr = _boot(keep, n_boot) if keep else {"n": 0, "delta": float("nan"), "lo": float("nan"), "hi": float("nan")}
    ra = sum(A[q]["refused"] for q in qs)
    rb = sum(B[q]["refused"] for q in qs)
    ca = sum(A[q]["y"] for q in qs)
    cb = sum(B[q]["y"] for q in qs)
    k = abs(ra - rb)
    lo = hi = ca - cb
    if k:
        adj, sign = (A, -1) if ra < rb else (B, 1)  # sign: effect on A-B of losing a correct answer
        answered = [adj[q]["y"] for q in qs if not adj[q]["refused"]]
        c_ans = sum(answered)
        most, fewest = min(k, c_ans), max(0, k - (len(answered) - c_ans))
        lo, hi = sorted(((ca - cb) + sign * most, (ca - cb) + sign * fewest))
    return {"neither_refused": nr,
            "equal_abstention": {"n": n, "refusals_a": ra, "refusals_b": rb, "extra_refusals": k,
                                 "lower": lo / n, "upper": hi / n},
            "credit_on_refusals": {"a": sum(A[q]["y"] for q in qs if A[q]["refused"]),
                                   "b": sum(B[q]["y"] for q in qs if B[q]["refused"])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=os.environ.get("OUT_ROOT"), required="OUT_ROOT" not in os.environ)
    ap.add_argument("--n-boot", type=int, default=10000)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import collect_results as cr
    root = Path(a.out_root)
    out = {}
    for k in cr.CKPTS:
        d = root / "lme" / k
        if all((d / x / "DONE").is_file() for x in "TQ"):
            out[k] = analyze(cr.load_arm(d / "Q")["rows"], cr.load_arm(d / "T")["rows"], a.n_boot)
    (root / "matched_abstention.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
