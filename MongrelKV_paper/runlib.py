#!/usr/bin/env python3
"""Helper used by the run scripts: preflight checks, reuse of saved outputs, completion checks."""
import argparse, hashlib, json, os, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_results as cr  # noqa: E402

CODE = {
    "eval_longmemeval_s.py": "82f171b40a2f7c4dbeb888df93fac0a77c2929cc1677d024db83ac6773307e79",
    "eval_external_public_suite.py": "151d81e75c473e373307ddf169bbb49f32c41d9a03b897847cd14b18e58c2e81",
    "approach2_p57_dual_channel.py": "823c4f14bd2edc303ec0cf2e3fa8b822056fd05954583c3734e5c237cfc118e0",
    "approach2_p58_mongrel_kv.py": "320d2ce30be31f6e0f47722ee7161b14e4142b96e7733e9f9fb820532bdd9829",
    "memory_protocol.py": "61d8b09eb6d4dfd4ab3f11be4b82f5e8caeddd4433e3140e92c1f6d653bf5f97",
}
VO_SHA = "48014588a71e62d230d75a1c348d3d2c6a950a74599569ef61ef48b4da70ba99"
LOCOMO_MANIFEST_SHA = "cf31f460605a408a6c800df973ee7c1ab27a36e80193310cab41d3eccf57ab91"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


E = os.environ
root = lambda: Path(E["OUT_ROOT"])


def preflight(keys):
    t = Path(E["TRAIN_DIR"])
    sys.path.insert(0, str(t))
    import eval_longmemeval_s as ev
    from task_arithmetic_global_merge import compute_base_model_vo_fingerprint
    errs, soft = [], []
    for f, want in CODE.items():
        if not (t / f).is_file():
            errs.append(f"missing {t / f}")
        elif sha(t / f) != want:
            soft.append(f"{t / f} differs from the reviewed code (mindfall eval_longmemeval_s.py 82f171b4)")
    if sha(E["LME_DATA"]) != cr.LME_SHA:
        errs.append(f"{E['LME_DATA']} has the wrong SHA-256")
    r = ev.compute_retriever_fingerprint(E["RETRIEVER_DIR"])
    if r != cr.RET_SHA:
        errs.append(f"retriever fingerprint {r} != {cr.RET_SHA}")
    vo = compute_base_model_vo_fingerprint(E["BASE_MODEL"]).get("vo_basis_sha256")
    if vo != VO_SHA:
        soft.append(f"base model vo_basis_sha256={vo}, expected {VO_SHA}")
    for k in keys:
        if k == "base":
            continue
        d = Path(E["CKPT_" + k])
        for f in ("adapter_model.safetensors", "adapter_config.json"):
            if not (d / f).is_file():
                errs.append(f"missing {d / f}")
        if (d / "adapter_model.safetensors").is_file() and not sha(d / "adapter_model.safetensors").startswith(cr.CKPTS[k][2]):
            errs.append(f"{d}: adapter weights hash does not match {cr.CKPTS[k][2]}")
    import torch, peft, transformers  # noqa: F401
    import accelerate, safetensors, numpy  # noqa: F401
    import transformers.models.gemma4.modeling_gemma4  # noqa: F401
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        errs.append("no CUDA GPU with BF16 (the evaluator would silently fall back to CPU)")
    else:
        rec = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
        print("environment:", rec)
        p = root() / "environment.json"
        if p.is_file() and json.loads(p.read_text()) != rec:
            soft.append(f"environment changed since earlier runs: {p.read_text()}")
        else:
            p.write_text(json.dumps(rec))
    if E.get("ALLOW_DRIFT") == "1":
        for s in soft:
            print("WARNING:", s)
    else:
        errs += [s + " (set ALLOW_DRIFT=1 only if intended)" for s in soft]
    if errs:
        sys.exit("PREFLIGHT FAILED:\n  " + "\n  ".join(errs))
    print("preflight ok")


def copy_in(d, gen, judge, arm, origin):
    (d / "gen").mkdir(parents=True, exist_ok=True)
    (d / "judge").mkdir(parents=True, exist_ok=True)
    for f in ("longmemeval_s_traces.jsonl", "longmemeval_s_report.json"):
        shutil.copyfile(Path(gen) / f, d / "gen" / f)
    for f in ("longmemeval_judge_traces.jsonl", "longmemeval_judge_report.json"):
        shutil.copyfile(Path(judge) / f, d / "judge" / f)
    (d / "source.json").write_text(json.dumps({"arm": arm, "origin": origin, "gen": str(gen), "judge": str(judge)}))
    (d / "DONE").touch()


def check_saved(k, ak, gen, judge):
    arm = cr.ARMS[ak][0]
    L = cr.load_arm(None, gen, judge, arm)
    errs = cr.config_errors(L["rep"], k, ak)
    m = cr.metrics(L["rows"])
    want = cr.info(k)[3][ak]
    if m["n"] != 500 or m["invalid"] or m["correct"] != want:
        errs.append(f"{m['correct']}/{m['n']} correct, {m['invalid']} invalid; ledger says {want}/500")
    if errs:
        raise ValueError("; ".join(errs))
    return L


def explicit_map():
    out = {}
    p = E.get("REUSE_MAP", "")
    if p and Path(p).is_file():
        for line in Path(p).read_text().splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                k, ak, g, j = line.split()
                if (k not in cr.CKPTS and k != "base") or ak not in cr.info(k)[3]:
                    sys.exit(f"{p}: {k} {ak} is not an existing ledger arm")
                out[(k, ak)] = (os.path.expandvars(g), os.path.expandvars(j))
    return out


def distinct(L):
    return hashlib.sha256(json.dumps([[q, r["pred"], r["y"]] for q, r in L["rows"].items()]).encode()).hexdigest()


def reuse(keys, if_missing):
    emap, missing = explicit_map(), []
    for k in keys:
        for ak in "TGQ":
            if ak not in cr.info(k)[3]:
                continue
            d = root() / "lme" / k / ak
            if (d / "DONE").is_file():
                print(f"{k} {ak}: already present ({json.loads((d / 'source.json').read_text())['origin']})")
                continue
            if (d / "source.json").is_file():
                print(f"{k} {ak}: regeneration in progress")
                continue
            arm = cr.ARMS[ak][0]
            if (k, ak) in emap:
                g, j = emap[(k, ak)]
                try:
                    check_saved(k, ak, g, j)
                except Exception as e:  # noqa: BLE001
                    sys.exit(f"REUSE_MAP entry {k} {ak} rejected: {e}")
                copy_in(d, g, j, arm, "reused")
                print(f"{k} {ak}: reused {g} and {j}")
                continue
            if k == "base":
                base = Path(E.get("SAVED_BASE_DIR") or "/nonexistent")
            else:
                run, ck = cr.CKPTS[k][1].split("/")
                base = Path(E["SAVED_ROOT"]) / run  # recipes use eval/<checkpoint>; KV outputs were not recorded
            reps = sorted(base.rglob("longmemeval_s_report.json")) if base.is_dir() else []
            juds = sorted(p.parent for p in base.rglob("longmemeval_judge_traces.jsonl")) if reps else []
            found, why = {}, []
            for rp in reps:
                try:
                    rep = json.loads(rp.read_text())
                    if cr.config_errors(rep, k, ak):
                        continue
                    for jd in juds:
                        jr = json.loads((jd / "longmemeval_judge_report.json").read_text())
                        names = jr.get("arms_evaluated") or []
                        if not any(n == arm or n.endswith("::" + arm) for n in names):
                            continue
                        try:
                            L = check_saved(k, ak, rp.parent, jd)
                            found.setdefault(distinct(L), (rp.parent, jd))
                        except Exception as e:  # noqa: BLE001
                            why.append(f"{jd}: {e}")
                except Exception as e:  # noqa: BLE001
                    why.append(f"{rp}: {e}")
            if len(found) == 1:
                g, j = next(iter(found.values()))
                copy_in(d, g, j, arm, "reused")
                print(f"{k} {ak}: reused {g} and {j}")
            else:
                reason = "several different candidates; name one in REUSE_MAP" if found else f"no valid saved output under {base}"
                missing.append(f"{k} {ak}: {reason}" + ("".join("\n      " + w for w in why[:3])))
    if missing:
        print("Saved outputs not found:\n  " + "\n  ".join(missing))
        if if_missing != "regen":
            sys.exit("Add these to REUSE_MAP (see reuse_map.example.tsv), or rerun with IF_MISSING=regen, or MODE=regen.")
        print(f"{len(missing)} missing arms will be regenerated.")


def lock(name, value):
    value = value.strip()
    p = root() / f".lock_{name}"
    if p.is_file() and p.read_text().strip() != value:
        sys.exit(f"{name} was '{p.read_text().strip()}' for this OUT_ROOT, now '{value}'. Keep it or choose a new OUT_ROOT.")
    p.write_text(value)


def planmode(mode):
    """Drop copies imported by an earlier reuse --plan if the user switches to regen."""
    if mode == "regen":
        for f in (root() / "lme").glob("*/*/source.json"):
            if f.parent.parent.name in cr.CKPTS and json.loads(f.read_text())["origin"] == "reused":
                shutil.rmtree(f.parent)


def gen_done(d):
    p = Path(d) / "gen" / "longmemeval_s_report.json"
    return p.is_file() and json.loads(p.read_text()).get("status") == "final"


def drift(k, ak):
    d = root() / "lme" / k / ak
    rep = json.loads((d / "gen" / "longmemeval_s_report.json").read_text())
    n = json.loads((d / "source.json").read_text())["n"]
    errs = cr.config_errors(rep, k, ak, n)
    if cr.ARMS[ak][0].startswith("mongrel_kv_") and rep.get("startup_equiv_passed") is not True:
        errs.append("startup equivalence gate did not pass")
    mine = {r["question_id"]: r["packed_d_ids_sha256"] for r in cr.read_jsonl(d / "gen" / "longmemeval_s_traces.jsonl")}
    for other in sorted((root() / "lme" / k).glob("*/DONE")):
        o = {r["question_id"]: r.get("packed_d_ids_sha256") for r in cr.read_jsonl(other.parent / "gen" / "longmemeval_s_traces.jsonl")}
        bad = [q for q in mine if o.get(q) != mine[q]]
        if bad:
            errs.append(f"packed evidence differs from {other.parent.name} on {len(bad)} questions")
    if errs:
        sys.exit(f"{k} {ak}: " + "; ".join(errs))


def finish(k, ak, jdir=None):
    d = root() / "lme" / k / ak
    s = json.loads((d / "source.json").read_text())
    L = cr.load_arm(d, judge_dir=jdir, arm=s["arm"])
    m = cr.metrics(L["rows"])
    if m["n"] != s.get("n", 500):
        sys.exit(f"{d}: expected {s.get('n', 500)} rows, got {m['n']}")
    if m["invalid"] and E.get("ALLOW_INVALID") != "1":
        sys.exit(f"{jdir or d}: {m['invalid']} invalid judge verdicts. Inspect judge_raw in longmemeval_judge_traces.jsonl.")
    ((Path(jdir).parent if jdir else d) / "DONE").touch()
    print(f"{k} {ak}: {m['correct']}/{m['n']} correct")


def locomo_check(manifest):
    if sha(manifest) != LOCOMO_MANIFEST_SHA:
        msg = f"{manifest} differs from the reviewed 500-question manifest"
        if E.get("ALLOW_DRIFT") != "1":
            sys.exit(msg)
        print("WARNING:", msg)


def ext_finish(d, k, scope, arms):
    rep = json.loads((Path(d) / "external_suite_report.json").read_text())
    c = rep["run_config"]
    n = len(cr.read_jsonl(Path(d) / "external_suite_traces.jsonl"))
    if rep.get("status") != "final" or n != 500 or c.get("scope") != scope or not (c.get("adapter_sha256") or "").startswith(cr.CKPTS[k][2]) \
            or sorted(rep.get("arms_requested", [])) != sorted(arms.split(",")):
        sys.exit(f"{d}: external report failed validation")
    (Path(d) / "DONE").touch()


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "preflight": preflight(a)
    elif cmd == "reuse": reuse(a[1:], a[0])
    elif cmd == "lock": lock(*a)
    elif cmd == "mark": (Path(a[0]) / "source.json").write_text(json.dumps({"arm": cr.ARMS[a[1]][0], "origin": "new", "n": int(a[2])}))
    elif cmd == "planmode": planmode(*a)
    elif cmd == "gen_done": sys.exit(0 if gen_done(a[0]) else 1)
    elif cmd == "drift": drift(*a)
    elif cmd == "finish": finish(*a)
    elif cmd == "locomo_check": locomo_check(*a)
    elif cmd == "ext_finish": ext_finish(*a)
    else: sys.exit("unknown command " + cmd)
