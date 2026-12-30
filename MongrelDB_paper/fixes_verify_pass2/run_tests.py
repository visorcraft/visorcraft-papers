"""Run prebuilt workspace test binaries in parallel. usage: run_tests.py REPO ARTIFACTS_JSON OUTDIR [workers] [timeout] [filter_regex]"""
import json, os, sys, re, subprocess, time, concurrent.futures as cf, signal
repo, art, out = sys.argv[1:4]; W = int(sys.argv[4]) if len(sys.argv)>4 else 6; TO = int(sys.argv[5]) if len(sys.argv)>5 else 1200
flt = sys.argv[6] if len(sys.argv)>6 else "."
os.makedirs(out, exist_ok=True)
bins = []
for l in open(art):
    if not l.startswith("{"): continue
    j = json.loads(l)
    if j.get("reason")=="compiler-artifact" and j.get("executable") and j["profile"]["test"]:
        crate = os.path.basename(os.path.dirname(j["manifest_path"]))
        name = f'{crate}__{j["target"]["kind"][0]}__{j["target"]["name"]}'
        if re.search(flt, name): bins.append((name, crate, j["executable"], j["target"]["kind"][0], j["target"]["name"]))
def one(b):
    name, crate, exe, kind, tn = b
    d = f"{repo}/crates/{crate}"; env = dict(os.environ, CARGO_MANIFEST_DIR=d, CARGO_PKG_NAME=crate, RUST_TEST_THREADS="4")
    t = time.time(); lf = f"{out}/{name}.log"
    with open(lf, "w") as f:
        p = subprocess.Popen([exe], cwd=d, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        try: rc = p.wait(TO)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait(); rc = "timeout"
    txt = open(lf, errors="replace").read()
    m = re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", txt)
    pa, fa, ig = map(int, m[-1]) if m else (0,0,0)
    failed = re.findall(r"^test (\S+) \.\.\. FAILED", txt, re.M)
    r = dict(name=name, crate=crate, kind=kind, target=tn, rc=rc, passed=pa, failed=fa, ignored=ig, secs=round(time.time()-t,1), failures=failed)
    print(json.dumps(r), flush=True); return r
bins=[b for b in bins if b[4] not in ("crash_process","cross_process_lock")]
bins.sort(key=lambda b: (b[4] not in ("point_lookup_runs","checkpoint","c_smoke_test","controlled_scan_streaming","deep_adversarial"), b[0]))
with cf.ThreadPoolExecutor(W) as ex: res = list(ex.map(one, bins))
json.dump(res, open(f"{out}/summary.json","w"), indent=1)
print("TESTS_DONE", len(res), sum(r["passed"] for r in res), sum(r["failed"] for r in res), sum(r["ignored"] for r in res), [r["name"] for r in res if r["rc"]!=0])
