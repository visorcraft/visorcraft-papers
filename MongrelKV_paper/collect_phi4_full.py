#!/usr/bin/env python3
"""Collect full second-judge (microsoft/phi-4) results across T, F, G, Q, FQ.

Reuses collect_results.py's exact load_arm, metrics, contrast (stratified paired
bootstrap, seed 42), and kappa implementations so all numbers are directly
comparable with the primary Qwen2.5-14B-Instruct judge.

Usage:
    python3 collect_phi4_full.py --out-root "$OUT_ROOT" > "$OUT_ROOT/RESULTS_phi4_full.md"

Also writes <out-root>/results_phi4_full.json. Standard library only.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_results as cr  # noqa: E402

TARGET_ARMS = ("T", "F", "G", "Q", "FQ")
CONTRASTS = (
    ("F", "T"),
    ("G", "F"),
    ("Q", "G"),
    ("Q", "T"),
    ("FQ", "F"),
    ("FQ", "T"),
    ("FQ", "G"),
    ("Q", "FQ"),
)


def pair_agreement(rows_a, rows_b):
    """Exact agreement and Cohen's kappa over shared valid binary verdicts."""
    qs = [
        q for q in sorted(rows_a)
        if q in rows_b and rows_a[q]["y"] is not None and rows_b[q]["y"] is not None
    ]
    if not qs:
        return None
    xs = [rows_a[q]["y"] for q in qs]
    ys = [rows_b[q]["y"] for q in qs]
    agree = sum(a == b for a, b in zip(xs, ys)) / len(qs)
    return {
        "n": len(qs),
        "agree": agree,
        "kappa": cr.kappa(xs, ys),
        "xs": xs,
        "ys": ys,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=os.environ.get("OUT_ROOT"), required="OUT_ROOT" not in os.environ)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--quant-margin", type=float, default=3.0)
    ap.add_argument("--path-margin", type=float, default=2.0)
    a = ap.parse_args()

    root, nb = Path(a.out_root), a.n_boot
    warn = []
    j1_arms, j2_arms = {}, {}

    for k in cr.CKPTS:
        for ak in TARGET_ARMS:
            d1 = root / "lme" / k / ak
            d2 = root / "judge2" / k / ak
            if (d1 / "DONE").is_file():
                try:
                    j1_arms[(k, ak)] = cr.load_arm(d1)
                except Exception as e:  # noqa: BLE001
                    warn.append(f"judge1 {k} {ak} EXCLUDED: {e}")
            if not (d2 / "DONE").is_file():
                continue
            try:
                L2 = cr.load_arm(d1, judge_dir=d2 / "judge", arm=cr.ARMS[ak][0])
                m2 = cr.metrics(L2["rows"])
                errs = cr.config_errors(L2["rep"], k, ak, 500)
                if errs:
                    raise ValueError("; ".join(errs))
                if m2["n"] != 500:
                    raise ValueError(f"expected 500 rows, got {m2['n']}")
                if m2["invalid"]:
                    warn.append(f"judge2 {k} {ak}: {m2['invalid']} invalid verdicts")
                j2_arms[(k, ak)] = L2
            except Exception as e:  # noqa: BLE001
                warn.append(f"judge2 {k} {ak} EXCLUDED: {e}")

    M1 = {kx: cr.metrics(L["rows"]) for kx, L in j1_arms.items()}
    M2 = {kx: cr.metrics(L["rows"]) for kx, L in j2_arms.items()}

    def r2(k, x):
        return j2_arms[(k, x)]["rows"] if (k, x) in j2_arms else None

    def r1(k, x):
        return j1_arms[(k, x)]["rows"] if (k, x) in j1_arms else None

    def C2(k, x, y, **kw):
        if r2(k, x) is None or r2(k, y) is None:
            return None
        try:
            return cr.contrast(r2(k, x), r2(k, y), nb, **kw)
        except ValueError as e:
            warn.append(f"phi4 {k} {x}-{y} EXCLUDED: {e}")
            return None

    res = {
        "settings": {
            "n_boot": nb,
            "seed": 42,
            "quant_margin": a.quant_margin,
            "path_margin": a.path_margin,
            "arms": list(TARGET_ARMS),
            "judge2_lock": (root / ".lock_judge2").read_text().strip() if (root / ".lock_judge2").is_file() else None,
            "judge1_lock": (root / ".lock_judge1").read_text().strip() if (root / ".lock_judge1").is_file() else None,
        },
        "arms": {},
        "contrasts": {},
        "kappa": {},
        "warnings": [],
    }

    P = print
    pct, ci = cr.pct, cr.ci

    P("# MongrelKV paper results: full second judge (microsoft/phi-4)\n")
    P("Values in percent or percentage points. Brackets are 95% stratified paired bootstrap intervals (10,000 resamples, seed 42). n/a = not run or excluded.\n")

    P("## Arms found (microsoft/phi-4 vs Qwen2.5-14B-Instruct)\n")
    P("| Checkpoint | Arm | phi-4 correct/n | phi-4 acc (%) | phi-4 ans (%) | phi-4 _abs | phi-4 FA (%) | phi-4 inv | Qwen correct/n | Agree (%) | Kappa |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    all_xs, all_ys = [], []
    per_ckpt_pool = {k: ([], []) for k in cr.CKPTS}
    for k in cr.CKPTS:
        for ak in TARGET_ARMS:
            if (k, ak) not in M2:
                continue
            m2 = M2[(k, ak)]
            m1 = M1.get((k, ak))
            ag = pair_agreement(r1(k, ak), r2(k, ak)) if r1(k, ak) and r2(k, ak) else None
            if ag:
                all_xs.extend(ag["xs"])
                all_ys.extend(ag["ys"])
                per_ckpt_pool[k][0].extend(ag["xs"])
                per_ckpt_pool[k][1].extend(ag["ys"])
            q_str = f"{m1['correct']}/{m1['n']}" if m1 else "n/a"
            ag_str = pct(ag["agree"]) if ag else "n/a"
            kap_str = f"{ag['kappa']:.3f}" if ag else "n/a"
            P(
                f"| {cr.info(k)[0]} | {ak} | {m2['correct']}/{m2['n']} | {pct(m2['acc'])} | "
                f"{pct(m2['ans'])} | {m2['abs_correct']}/{m2['abs_n']} | {pct(m2['fa'])} | "
                f"{m2['invalid']} | {q_str} | {ag_str} | {kap_str} |"
            )
            res["arms"][f"{k}/{ak}"] = dict(
                m2,
                qwen_correct=m1["correct"] if m1 else None,
                qwen_acc=m1["acc"] if m1 else None,
                agree_vs_qwen=ag["agree"] if ag else None,
                kappa_vs_qwen=ag["kappa"] if ag else None,
            )

    P("\n## Ladder on LongMemEval-S under microsoft/phi-4 (accuracy %)\n")
    P("| Checkpoint | T | F | G | Q | FQ |")
    P("|---|---|---|---|---|---|")
    for k in cr.CKPTS:
        P(
            f"| {cr.info(k)[0]} | "
            + " | ".join(pct(M2.get((k, x), {}).get("acc")) for x in TARGET_ARMS)
            + " |"
        )

    P("\n## Paired contrasts under microsoft/phi-4 (points, stratified paired bootstrap, seed 42)\n")
    P("| Checkpoint | F-T | G-F | Q-G | Q-T | FQ-F | FQ-T | FQ-G | Q-FQ |")
    P("|---|---|---|---|---|---|---|---|---|")
    for k in cr.CKPTS:
        row_c = {f"{x}-{y}": C2(k, x, y) for x, y in CONTRASTS}
        res["contrasts"][k] = row_c
        P(f"| {cr.info(k)[0]} | " + " | ".join(ci(row_c[f"{x}-{y}"]) for x, y in CONTRASTS) + " |")

    P(f"\nMargin checks under microsoft/phi-4. Path: |F-T| <= {a.path_margin:g}. Quantization equivalence: 90% CI inside +/-{a.quant_margin:g}.\n")
    for k in cr.CKPTS:
        row_c = res["contrasts"][k]
        ft, qg, fqf = row_c["F-T"], row_c["Q-G"], row_c["FQ-F"]
        if ft or qg or fqf:
            s_ft = "n/a" if not ft else (
                f"{'PASS' if abs(100 * ft['delta']) <= a.path_margin + 1e-9 else 'EXCEEDED'} "
                f"(delta={100 * ft['delta']:+.1f}, McNemar p={ft['p']:.4f})"
            )
            s_qg = "n/a" if not qg else (
                f"{'EQUIVALENT' if -a.quant_margin <= 100 * qg['lo90'] and 100 * qg['hi90'] <= a.quant_margin else 'NOT SHOWN'} "
                f"(90% CI [{100 * qg['lo90']:+.1f}, {100 * qg['hi90']:+.1f}], McNemar p={qg['p']:.4f})"
            )
            s_fqf = "n/a" if not fqf else (
                f"{'EQUIVALENT' if -a.quant_margin <= 100 * fqf['lo90'] and 100 * fqf['hi90'] <= a.quant_margin else 'NOT SHOWN'} "
                f"(90% CI [{100 * fqf['lo90']:+.1f}, {100 * fqf['hi90']:+.1f}], McNemar p={fqf['p']:.4f})"
            )
            P(f"- {cr.info(k)[0]}: path F-T {s_ft}; quant Q-G {s_qg}; quant FQ-F {s_fqf}")

    P("\n## Inter-judge agreement: Cohen's kappa (microsoft/phi-4 vs Qwen2.5-14B-Instruct)\n")
    P("| Checkpoint | T | F | G | Q | FQ | Pooled (all arms) | Pooled agree (%) |")
    P("|---|---|---|---|---|---|---|---|")
    for k in cr.CKPTS:
        k_cells = []
        k_map = {}
        for ak in TARGET_ARMS:
            entry = res["arms"].get(f"{k}/{ak}")
            kap = entry.get("kappa_vs_qwen") if entry else None
            k_map[ak] = kap
            k_cells.append("n/a" if kap is None else f"{kap:.3f}")
        px, py = per_ckpt_pool[k]
        p_kap = cr.kappa(px, py) if px else None
        p_agr = sum(x == y for x, y in zip(px, py)) / len(px) if px else None
        k_map["pooled_kappa"] = p_kap
        k_map["pooled_agree"] = p_agr
        k_map["pooled_n"] = len(px)
        res["kappa"][k] = k_map
        P(
            f"| {cr.info(k)[0]} | "
            + " | ".join(k_cells)
            + f" | {'n/a' if p_kap is None else f'{p_kap:.3f}'} | {pct(p_agr)} |"
        )

    if all_xs:
        g_kap = cr.kappa(all_xs, all_ys)
        g_agr = sum(x == y for x, y in zip(all_xs, all_ys)) / len(all_xs)
        res["kappa"]["grand_pooled"] = {"n": len(all_xs), "kappa": g_kap, "agree": g_agr}
        P(f"\nGrand pooled agreement across all {len(all_xs)} verdicts: exact agreement {100 * g_agr:.2f}%, Cohen's kappa = {g_kap:.4f}.")

    P("\n## Warnings\n")
    dedup_warn = list(dict.fromkeys(warn))
    P("\n".join(f"- {w}" for w in dedup_warn) or "None.")
    res["warnings"] = dedup_warn
    (root / "results_phi4_full.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
