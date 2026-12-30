#!/usr/bin/env python3
"""Collect the numbers for every [PENDING] table of the MongrelKV paper draft.

Usage:
    python3 collect_results.py --out-root "$OUT_ROOT" | tee "$OUT_ROOT/RESULTS.md"

Standard library only. The stratified bootstrap, McNemar test and conversation-clustered
bootstrap reproduce compute_stratified_paired_bootstrap, compute_mcnemar_exact_p
(train/eval_longmemeval_s.py) and compute_clustered_paired_bootstrap
(train/eval_external_public_suite.py), so saved judge verdicts do not have to be recomputed.
Also writes <out-root>/results.json.
"""
import argparse, collections, json, math, os, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "patches"))
import matched_abstention  # noqa: E402

T_, G_, Q_, L22_ = "prompt_text_rag", "mongrel_kv_bf16", "mongrel_kv_l23q8_restq4", "mongrel_kv_fa_plus_22_bf16"
ARMS = {  # key: (evaluator arm, scope)
    "T": (T_, "fa_5_11_17_23"),
    "F": (G_, "full_0_23"),
    "G": (G_, "fa_5_11_17_23"),
    "Q": (Q_, "fa_5_11_17_23"),
    "L22": (L22_, "fa_5_11_17_23"),
    "A": (G_, "paper_fa_plus_21_22"),
    "B": (G_, "full_0_23"),
    "FQ": (Q_, "full_0_23"),   # complete state, INT8 on layer 23, INT4 elsewhere
    "F8": (Q_, "full_0_23"),   # complete state, uniform INT8 (patched evaluator)
}
# key: (paper name, path under CKPT_ROOT, adapter sha256 (prefix or full), ledger correct counts of 500)
CKPTS = {
    "v8_180": ("v8/180", "stage1_r32_text_teacher_v44bal7_v8/checkpoint-180",
               "30300c07222f3e6866ff177b7b2dd839f0b7f9a7603295cc9a40373f2c8b605f", {"T": 281, "Q": 236}),
    "v8base_180": ("v8base/180", "stage1_r32_text_teacher_v44bal7_v8base/checkpoint-180",
                   "bb458b19da6b22113b5430c80bc860d9f75f8646c19b2aee45c9d485655fe164", {"T": 259, "Q": 231}),
    "v2_10": ("v8base_180_v2/10", "s2_v8base_180_v2/checkpoint-10", "f7b2d938e73f1bf2", {"T": 267, "Q": 236}),
    "v2_20": ("v8base_180_v2/20", "s2_v8base_180_v2/checkpoint-20", "fe6ff6af1842af94", {"T": 268, "Q": 236}),
    "v2_30": ("v8base_180_v2/30", "s2_v8base_180_v2/adapter_final",
              "0d6fdcdac35b1b085d624611c75b0672c7dcaa311d49082947eb272cba3c5056", {"T": 266, "G": 232, "Q": 239}),
    "v8anchor_30": ("v8anchor/30", "stage1_r32_text_teacher_v44bal7_v8base135_to_v8anchor/checkpoint-30",
                    "1c8edaced92e1f60", {"T": 264, "Q": 240}),
}
# Stored K+V bytes per token on Bolt E4B, scales included, headers excluded.
# (global bytes/token, local bytes/token). MongrelKV stores every token on every layer.
STORAGE = {"G": (16384, 0), "Q": (5632, 0), "F": (16384, 40960), "FQ": (5632, 11520), "F8": (8704, 21760)}
BASE = ("frozen base", "", "", {"T": 224, "Q": 204})
LME_SHA = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
RET_SHA = "a483def1e943f03202ca710a1ac1da7b5c855ad6bec539ef9bbf39978ee7203f"


def info(key):
    return BASE if key == "base" else CKPTS[key]


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def judge_key(row, arm):
    hits = [k for k in row.get("arms", {}) if k == arm or k.endswith("::" + arm)]
    return hits[0] if len(hits) == 1 else None


def load_arm(d, gen_dir=None, judge_dir=None, arm=None):
    """Return per-question records for one arm, or raise ValueError saying why it is unusable."""
    gen_dir = Path(gen_dir or Path(d) / "gen")
    judge_dir = Path(judge_dir or Path(d) / "judge")
    if arm is None:
        arm = json.loads((Path(d) / "source.json").read_text())["arm"]
    rep = json.loads((gen_dir / "longmemeval_s_report.json").read_text())
    if rep.get("status") != "final":
        raise ValueError("generation report is not final")
    gen = {}
    for r in read_jsonl(gen_dir / "longmemeval_s_traces.jsonl"):
        if arm in (r.get("arms") or {}):
            gen[str(r["question_id"])] = r
    out = {}
    for r in read_jsonl(judge_dir / "longmemeval_judge_traces.jsonl"):
        k = judge_key(r, arm)
        if k is None:
            continue
        q = str(r["question_id"])
        if q not in gen:
            raise ValueError(f"{q} judged but not generated")
        g, j = gen[q]["arms"][arm], r["arms"][k]
        if str(g.get("pred", "")) != str(j.get("pred", "")):
            raise ValueError(f"judge verdicts do not belong to these generations ({q})")
        out[q] = {"qtype": str(r.get("question_type") or "unknown"), "abs": bool(r.get("is_abstention")),
                  "y": j["score"].get("judge_correct"), "refused": bool(j["score"].get("pred_abstained")),
                  "pred": str(g.get("pred", "")), "raw": str(g.get("raw_pred", g.get("pred", ""))),
                  "pack": gen[q].get("packed_d_ids_sha256"), "doc": int(gen[q].get("doc_tokens") or 0), "words": int(j["score"].get("answer_raw_words", 0))}
    if len(out) != len(gen) or not out:
        raise ValueError(f"{len(out)} judged rows for {len(gen)} generated rows")
    out = dict(sorted(out.items()))  # same order the evaluator judges in
    return {"rows": out, "rep": rep}


def config_errors(rep, key, armkey, n=500):
    c = rep.get("run_config") or {}
    arm, scope = ARMS[armkey]
    want = {"dataset_sha256": LME_SHA, "n_items": n, "pack_order": "u_shape", "top_k": 8, "max_doc_tokens": 2048,
            "max_new_tokens": 128, "retriever_sha256": RET_SHA, "seed": 42, "adapter_scale": 1.0,
            "dtype": "torch.bfloat16"}
    if arm in (G_, Q_):  # scope does not affect T or L22
        want["scope"] = scope
    want["kv_uniform_bits"] = 8 if armkey == "F8" else None
    errs = [f"{k}={c.get(k)!r} (want {v!r})" for k, v in want.items() if c.get(k) != v]
    sha, have = info(key)[2], c.get("adapter_sha256")
    if key == "base":
        if have:
            errs.append("adapter present on base run")
    elif not have or not have.startswith(sha):
        errs.append(f"adapter_sha256={have!r}")
    return errs


def metrics(rows):
    R_ = list(rows.values())
    v = [r for r in R_ if r["y"] is not None]
    na = [r for r in v if not r["abs"]]
    ab = [r for r in v if r["abs"]]
    na_all = [r for r in R_ if not r["abs"]]
    mean = lambda xs: sum(r["y"] for r in xs) / len(xs) if xs else None
    return {"n": len(R_), "invalid": len(R_) - len(v), "correct": int(sum(r["y"] for r in v)), "acc": mean(v),
            "ans": mean(na), "abs_correct": int(sum(r["y"] for r in ab)), "abs_n": len(ab),
            "fa": sum(r["refused"] for r in na_all) / len(na_all) if na_all else None,
            "words": sum(r["words"] for r in R_) / len(R_)}


# ---------- statistics, mirroring the evaluator ----------
def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    lf = math.lgamma(n + 1)
    return min(1.0, 2.0 * sum(math.exp(lf - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0))
                              for k in range(min(b, c) + 1)))


def strat_boot(pairs, nb=10000, seed=42):
    """pairs: list of (stratum, a, b)."""
    st = collections.defaultdict(list)
    for s, a, b in pairs:
        st[s].append(a - b)
    strata = [st[k] for k in sorted(st)]
    n = len(pairs)
    rng = random.Random(seed)
    ds = []
    for _ in range(nb):
        acc = 0.0
        for s in strata:
            m = len(s)
            rr = rng.randrange
            for _j in range(m):
                acc += s[rr(m)]
        ds.append(acc / n)
    ds.sort()
    return {"n": n, "delta": sum(a - b for _, a, b in pairs) / n, "lo": ds[int(0.025 * nb)],
            "hi": ds[min(nb - 1, int(0.975 * nb))], "lo90": ds[int(0.05 * nb)], "hi90": ds[min(nb - 1, int(0.95 * nb))]}


def clus_boot(pairs, nb=10000, seed=42):
    cl = collections.defaultdict(list)
    for s, a, b in pairs:
        cl[s].append(a - b)
    cs = [(sum(cl[k]), len(cl[k])) for k in sorted(cl)]
    n = len(pairs)
    rng = random.Random(seed)
    ds = []
    for _ in range(nb):
        tot = cnt = 0
        for _i in range(len(cs)):
            t, c = cs[rng.randrange(len(cs))]
            tot += t
            cnt += c
        ds.append(tot / cnt)
    ds.sort()
    return {"n": n, "clusters": len(cs), "delta": sum(a - b for _, a, b in pairs) / n, "lo": ds[int(0.025 * nb)],
            "hi": ds[min(nb - 1, int(0.975 * nb))]}


def contrast(A, B, nb, only_answerable=False, restrict=False):
    """A minus B on shared questions."""
    qs = [q for q in sorted(A) if q in B]
    if not restrict and (len(qs) != len(A) or len(qs) != len(B)):
        raise ValueError("arms cover different questions")
    drift = [q for q in qs if A[q]["pack"] != B[q]["pack"]]
    if drift:
        raise ValueError(f"packed evidence differs on {len(drift)} questions, e.g. {drift[0]}")
    pairs = [(A[q]["qtype"], A[q]["y"], B[q]["y"]) for q in qs
             if A[q]["y"] is not None and B[q]["y"] is not None and not (only_answerable and A[q]["abs"])]
    res = strat_boot(pairs, nb)
    w = sum(1 for _, a, b in pairs if a > b)
    l = sum(1 for _, a, b in pairs if b > a)
    res.update(wins=w, losses=l, p=mcnemar(w, l))
    return res


def kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


# ---------- output ----------
pct = lambda x, d=1: "n/a" if x is None else f"{100 * x:.{d}f}"
ci = lambda r, d=1: "n/a" if not r else f"{100 * r['delta']:+.{d}f} [{100 * r['lo']:+.{d}f}, {100 * r['hi']:+.{d}f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=os.environ.get("OUT_ROOT"), required="OUT_ROOT" not in os.environ)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--quant-margin", type=float, default=3.0, help="equivalence margin for Q-G, points")
    ap.add_argument("--path-margin", type=float, default=2.0, help="largest acceptable |F-T|, points")
    ap.add_argument("--locomo-metric", default="ans_f1", choices=["ans_f1", "contains_gold", "em"])
    a = ap.parse_args()
    root, nb = Path(a.out_root), a.n_boot
    warn, res = [], {"settings": vars(a)}

    arms, src = {}, {}
    for key in list(CKPTS) + ["base"]:
        for ak in ARMS:
            d = root / "lme" / key / ak
            if not (d / "DONE").is_file():
                continue
            try:
                L = load_arm(d)
                m = metrics(L["rows"])
                n = 500 if ak in ("T", "F", "G", "Q", "FQ", "F8") else m["n"]
                errs = config_errors(L["rep"], key, ak, n)
                if errs:
                    raise ValueError("; ".join(errs))
                if m["invalid"]:
                    warn.append(f"{key} {ak}: {m['invalid']} invalid judge verdicts")
                led = info(key)[3].get(ak)
                s = json.loads((d / "source.json").read_text())
                if led is not None and m["correct"] != led:
                    warn.append(f"{key} {ak}: {m['correct']}/500 correct here, ledger has {led}/500")
                arms[(key, ak)], src[(key, ak)] = L, s.get("origin", "?")
            except Exception as e:  # noqa: BLE001
                warn.append(f"{key} {ak} EXCLUDED: {e}")
    rows = lambda k, x: arms[(k, x)]["rows"] if (k, x) in arms else None
    M = {kx: metrics(L["rows"]) for kx, L in arms.items()}

    def C(k, x, y, **kw):
        if rows(k, x) is None or rows(k, y) is None:
            return None
        try:
            return contrast(rows(k, x), rows(k, y), nb, **kw)
        except ValueError as e:
            warn.append(f"{k} {x}-{y} EXCLUDED: {e}")
            return None

    P = print
    P("# MongrelKV paper results\n")
    P("Values in percent or percentage points. Brackets are 95% paired intervals. n/a = not run or excluded.\n")
    P("## Arms found\n\n| checkpoint | arm | origin | correct/n | invalid verdicts | ledger correct |\n|---|---|---|---|---|---|")
    res["arms"] = {}
    for (k, x), m in M.items():
        P(f"| {info(k)[0]} | {x} | {src[(k, x)]} | {m['correct']}/{m['n']} | {m['invalid']} | {info(k)[3].get(x, '')} |")
        rep = arms[(k, x)]["rep"]
        g = rep.get("startup_equiv_report") or {}
        res["arms"][f"{k}/{x}"] = dict(m, origin=src[(k, x)], elapsed_s=rep.get("elapsed_s"),
                                       startup_equiv_passed=rep.get("startup_equiv_passed"),
                                       long_cosine=g.get("concat_full_0_23_long_cosine"),
                                       decode_min_cosine=(g.get("cached_decode_continuation") or {}).get("min_cosine")
                                       if isinstance(g.get("cached_decode_continuation"), dict) else None)

    P("\n## tab:p1  Ladder on LongMemEval-S (accuracy %; F=T text = % identical answers)\n")
    P("| Checkpoint | T | F | G | Q | F=T text (pred) | F=T text (raw_pred) |\n|---|---|---|---|---|---|---|")
    res["p1_identical"] = {}
    for k, (name, *_r) in CKPTS.items():
        f, t = rows(k, "F"), rows(k, "T")
        i1 = i2 = None
        if f and t:
            i1 = sum(f[q]["pred"] == t[q]["pred"] for q in f) / len(f)
            i2 = sum(f[q]["raw"] == t[q]["raw"] for q in f) / len(f)
            res["p1_identical"][k] = {"pred": i1, "raw_pred": i2}
        P(f"| {name} | " + " | ".join(pct(M.get((k, x), {}).get("acc")) for x in "TFGQ") + f" | {pct(i1)} | {pct(i2)} |")

    P("\n## tab:p2  Decomposition (points, stratified paired bootstrap, seed 42)\n")
    P("| Checkpoint | F-T | G-F | G-T | Q-G |\n|---|---|---|---|---|")
    res["p2"] = {}
    for k in list(CKPTS) + ["base"]:
        r = {f"{x}-{y}": C(k, x, y) for x, y in (("F", "T"), ("G", "F"), ("G", "T"), ("Q", "G"))}
        res["p2"][k] = r
        P(f"| {info(k)[0]} | " + " | ".join(ci(v) for v in r.values()) + " |")
    P(f"\nMargin checks. Path: |F-T| <= {a.path_margin:g}. Quantization equivalence: 90% CI of Q-G inside +/-{a.quant_margin:g}.\n")
    for k, r in res["p2"].items():
        ft, qg = r["F-T"], r["Q-G"]
        if ft or qg:
            s1 = "n/a" if not ft else ("PASS" if abs(100 * ft["delta"]) <= a.path_margin + 1e-9 else "EXCEEDED")
            s2 = "n/a" if not qg else ("EQUIVALENT" if -a.quant_margin <= 100 * qg["lo90"] and 100 * qg["hi90"] <= a.quant_margin else "NOT SHOWN")
            s2 += "" if not qg else f" (90% CI [{100 * qg['lo90']:+.1f}, {100 * qg['hi90']:+.1f}], McNemar p={qg['p']:.4f})"
            g = res["arms"].get(f"{k}/F", {})
            P(f"- {info(k)[0]}: path {s1}; quant {s2}; F gate long cos={g.get('long_cosine')} decode min cos={g.get('decode_min_cosine')}")

    P("\n## Quantized complete state (FQ = 24 layers, INT8 on 23 and INT4 elsewhere; F8 = 24 layers uniform INT8)\n")
    P("| Checkpoint | T | F | FQ | G | Q | FQ-F | FQ-T | FQ-G | Q-FQ | (Q-G)-(FQ-F) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    res["fq"] = {}
    for k in CKPTS:
        r = {f"{x}-{y}": C(k, x, y) for x, y in (("FQ", "F"), ("FQ", "T"), ("FQ", "G"), ("Q", "FQ"), ("F8", "F"), ("F8", "T"), ("FQ", "F8"))}
        r["interaction"] = None
        if r["FQ-F"] and r["Q-FQ"] and res["p2"][k]["Q-G"]:
            g_, q_, f_, fq_ = (rows(k, x) for x in ("G", "Q", "F", "FQ"))
            r["interaction"] = strat_boot([(g_[q]["qtype"], q_[q]["y"] - g_[q]["y"], fq_[q]["y"] - f_[q]["y"]) for q in sorted(g_)
                                           if None not in (g_[q]["y"], q_[q]["y"], f_[q]["y"], fq_[q]["y"])], nb)
        res["fq"][k] = r
        P(f"| {info(k)[0]} | " + " | ".join(pct(M.get((k, x), {}).get("acc")) for x in ("T", "F", "FQ", "G", "Q")) + " | "
          + " | ".join(ci(r[c]) for c in ("FQ-F", "FQ-T", "FQ-G", "Q-FQ", "interaction")) + " |")
    P("\n| Checkpoint | metric | T | F | FQ | F8 | G | Q |\n|---|---|---|---|---|---|---|---|")
    for k in CKPTS:
        if rows(k, "FQ") is None and rows(k, "F8") is None:
            continue
        for lab, f in (("accuracy", lambda m: pct(m["acc"])), ("answerable", lambda m: pct(m["ans"], 2)),
                       ("correct abstentions", lambda m: str(m["abs_correct"])), ("false abstention", lambda m: pct(m["fa"], 2))):
            P(f"| {info(k)[0]} | {lab} | " + " | ".join(f(M[(k, x)]) if (k, x) in M else "n/a" for x in ("T", "F", "FQ", "F8", "G", "Q")) + " |")
        for c in ("FQ-F", "F8-F"):
            v = res["fq"][k][c]
            if v:
                eq = "EQUIVALENT" if -a.quant_margin <= 100 * v["lo90"] and 100 * v["hi90"] <= a.quant_margin else "NOT SHOWN"
                res["fq"][k][c]["equivalent"] = eq == "EQUIVALENT"
    notes = [f"- {info(k)[0]} {c}: {ci(v)}, McNemar p={v['p']:.4f}, 90% CI [{100 * v['lo90']:+.1f}, {100 * v['hi90']:+.1f}]"
             + (f", within +/-{a.quant_margin:g}: {'yes' if v['equivalent'] else 'no'}" if "equivalent" in v else "")
             for k in CKPTS for c, v in res["fq"][k].items() if v and c != "interaction"]
    if notes:
        P("\n" + "\n".join(notes))

    docs = [r["doc"] for (k, x), L in arms.items() if k in CKPTS and x == "F" for r in L["rows"].values()]
    P("\n## Stored KV size (payload with scales; 'capped' is hypothetical, keeping only the last 512 local tokens)\n")
    P("| Arm | bytes/token | x G | MiB at 2048 | MiB at 2048 capped | mean MiB on F traces | mean MiB capped |\n|---|---|---|---|---|---|---|")
    res["storage"] = {"mean_doc_tokens": sum(docs) / len(docs) if docs else None, "arms": {}}
    MiB = 2 ** 20
    for x, (gb, lb) in STORAGE.items():
        full = lambda d: (gb + lb) * d / MiB
        cap = lambda d: (gb * d + lb * min(d, 512)) / MiB
        o = {"bytes_per_token": gb + lb, "mib_2048": full(2048), "mib_2048_capped": cap(2048),
             "mean_mib": sum(map(full, docs)) / len(docs) if docs else None,
             "mean_mib_capped": sum(map(cap, docs)) / len(docs) if docs else None}
        res["storage"]["arms"][x] = o
        f2 = lambda v: "n/a" if v is None else f"{v:.2f}"
        P(f"| {x} | {gb + lb} | {(gb + lb) / 16384:.2f} | {f2(o['mib_2048'])} | {f2(o['mib_2048_capped'])} | {f2(o['mean_mib'])} | {f2(o['mean_mib_capped'])} |")
    if docs:
        res["storage"]["max_doc_tokens"] = max(docs)
        P(f"\nPrefix length over F traces: mean {res['storage']['mean_doc_tokens']:.0f}, max {max(docs)} tokens.")

    P("\n## tab:p3  Dose response (accuracy % on the sweep's questions; recovery = (X-G)/(F-G))\n")
    P("| Checkpoint | n | G | +layer 22 | Subset A | Tail B | F | Summary effect: L22-G | recovery L22/A/B |\n|---|---|---|---|---|---|---|---|---|")
    res["p3"] = {}
    for k in CKPTS:
        sub = next((rows(k, x) for x in ("L22", "A", "B") if rows(k, x)), None)
        if sub is None:
            P(f"| {info(k)[0]} | n/a | | | | | | | |")
            continue
        acc = {}
        for x in ("G", "L22", "A", "B", "F"):
            r_ = rows(k, x)
            v = [r_[q]["y"] for q in sub if r_ and q in r_ and r_[q]["y"] is not None]
            acc[x] = sum(v) / len(v) if v else None
        eff = C(k, "L22", "G", restrict=True)
        span = None if acc["G"] is None or acc["F"] is None else acc["F"] - acc["G"]
        rec = [None if not span or acc[x] is None else (acc[x] - acc["G"]) / span for x in ("L22", "A", "B")]
        res["p3"][k] = {"n": len(sub), "acc": acc, "L22-G": eff, "A-G": C(k, "A", "G", restrict=True),
                        "B-G": C(k, "B", "G", restrict=True), "recovery": dict(zip(("L22", "A", "B"), rec))}
        P(f"| {info(k)[0]} | {len(sub)} | " + " | ".join(pct(acc[x]) for x in ("G", "L22", "A", "B", "F")) + f" | {ci(eff)} | "
          + " / ".join("n/a" if v is None else f"{100 * v:.0f}%" for v in rec) + " |")

    P(f"\n## tab:p4  LoCoMo, primary metric {a.locomo_metric} on answerable questions (x100), conversation-clustered CI\n")
    P("| Checkpoint | T | G-F | Q-G | F-T |\n|---|---|---|---|---|")
    res["p4"] = {}
    extra = []
    for k in CKPTS:
        g_d, f_d = root / "locomo" / k / "global", root / "locomo" / k / "full"
        if not ((g_d / "DONE").is_file() and (f_d / "DONE").is_file()):
            P(f"| {info(k)[0]} | n/a | n/a | n/a | n/a |")
            continue
        gt = {r["question_id"]: r for r in read_jsonl(g_d / "external_suite_traces.jsonl")}
        ft = {r["question_id"]: r for r in read_jsonl(f_d / "external_suite_traces.jsonl")}
        if set(gt) != set(ft) or any(gt[q]["packed_doc_sha256"] != ft[q]["packed_doc_sha256"] for q in gt):
            warn.append(f"{k} LoCoMo EXCLUDED: questions or packed evidence differ between runs")
            continue
        S = {q: {"T": gt[q]["arms"][T_]["score"], "G": gt[q]["arms"][G_]["score"], "Q": gt[q]["arms"][Q_]["score"],
                 "F": ft[q]["arms"][G_]["score"]} for q in sorted(gt)}
        out = {}
        for met, want_abs in (("ans_f1", False), ("contains_gold", False), ("em", False), ("false_abstain", False), ("abstain_recall", True)):
            qs = [q for q in S if bool(gt[q]["is_abstention"]) == want_abs]
            o = {x: sum(S[q][x][met] for q in qs) / len(qs) for x in "TFGQ"}
            for x, y in (("G", "F"), ("Q", "G"), ("F", "T"), ("Q", "T")):
                o[f"{x}-{y}"] = clus_boot([(gt[q]["sample_id"], S[q][x][met], S[q][y][met]) for q in qs], nb)
            out[met] = o
        out["words"] = {x: sum(S[q][x]["answer_raw_words"] for q in S) / len(S) for x in "TFGQ"}
        res["p4"][k] = out
        o = out[a.locomo_metric]
        P(f"| {info(k)[0]} | {pct(o['T'], 2)} | {ci(o['G-F'], 2)} | {ci(o['Q-G'], 2)} | {ci(o['F-T'], 2)} |")
        for met in ("ans_f1", "contains_gold", "em", "false_abstain", "abstain_recall"):
            o = out[met]
            extra.append(f"| {info(k)[0]} | {met} | " + " | ".join(pct(o[x], 2) for x in "TFGQ") + " | " + " | ".join(ci(o[c], 2) for c in ("G-F", "Q-G", "F-T", "Q-T")) + " |")
        extra.append(f"| {info(k)[0]} | answer words | " + " | ".join(f"{out['words'][x]:.1f}" for x in "TFGQ") + " | | | | |")
    if extra:
        P("\n### tab:p4 companion metrics\n\n| Checkpoint | metric | T | F | G | Q | G-F | Q-G | F-T | Q-T |\n|---|---|---|---|---|---|---|---|---|---|")
        P("\n".join(extra))

    P("\n## tab:p5  Frozen base weights\n\n| Metric | T | F | G | Q |\n|---|---|---|---|---|")
    cell = lambda f: " | ".join(f(M[("base", x)]) if ("base", x) in M else "n/a" for x in "TFGQ")
    P("| Accuracy (%) | " + cell(lambda m: pct(m["acc"])) + " |")
    P("| Answerable accuracy (%) | " + cell(lambda m: pct(m["ans"], 2)) + " |")
    P("| Correct abstentions | " + cell(lambda m: f"{m['abs_correct']}/{m['abs_n']}") + " |")
    P("| False abstention (%) | " + cell(lambda m: pct(m["fa"], 2)) + " |")

    P("\n## tab:p6  Q minus T on saved outputs\n")
    P("| Checkpoint | Delta | 95% paired CI | Second judge Delta | Matched-abstention Delta | Answerable Delta [CI] | McNemar p all / answerable | Kappa | n neither refused | Equal-abstention bounds |\n|---|---|---|---|---|---|---|---|---|---|")
    res["p6"] = {}
    for k in CKPTS:
        o, oa = C(k, "Q", "T"), C(k, "Q", "T", only_answerable=True)
        if not o:
            P(f"| {info(k)[0]} | n/a |" + " |" * 8)
            continue
        Qr, Tr = rows(k, "Q"), rows(k, "T")
        j2, kap, c2 = {}, None, None
        for x in "TQ":
            d = root / "judge2" / k / x
            if (d / "DONE").is_file():
                j2[x] = load_arm(root / "lme" / k / x, judge_dir=d / "judge", arm=ARMS[x][0])["rows"]
        if len(j2) == 2:
            c2 = contrast(j2["Q"], j2["T"], nb)
            both = [(A_[q]["y"], B_[q]["y"]) for A_, B_ in ((Qr, j2["Q"]), (Tr, j2["T"])) for q in A_
                    if A_[q]["y"] is not None and B_[q]["y"] is not None]
            kap = kappa([p[0] for p in both], [p[1] for p in both])
        ma = matched_abstention.analyze(Qr, Tr, n_boot=nb)
        res["p6"][k] = {"overall": o, "answerable": oa, "judge2": c2, "kappa": kap, "matched": ma}
        nr = ma["neither_refused"]
        b = ma["equal_abstention"]
        P(f"| {info(k)[0]} | {100 * o['delta']:+.1f} | [{100 * o['lo']:+.1f}, {100 * o['hi']:+.1f}] | {ci(c2)} | {ci(nr)} | {ci(oa)} | "
          f"{o['p']:.2g} / {oa['p']:.2g} | {'n/a' if kap is None else f'{kap:.3f}'} | {nr['n']} | [{100 * b['lower']:+.1f}, {100 * b['upper']:+.1f}] |")

    P("\n## Warnings\n")
    P("\n".join(f"- {w}" for w in dict.fromkeys(warn)) or "None.")
    res["warnings"] = list(dict.fromkeys(warn))
    tmp = root / f"results.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(root / "results.json")


if __name__ == "__main__":
    main()
