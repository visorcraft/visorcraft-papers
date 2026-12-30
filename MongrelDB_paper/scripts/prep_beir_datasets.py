#!/usr/bin/env python3
"""Download and SHA-256 verify the public BEIR (SciFact, FiQA, NFCorpus) and HotpotQA datasets.

Does not commit or bundle any corpus or embedding files. Verifies downloaded archives
against the recorded manifests in `data/exp1_meta.json` and `round2/data/meta.json`.

Usage:
    MONGRELDB_BENCH_ROOT=/path/to/visorcraft-papers/MongrelDB_paper python3 scripts/prep_beir_datasets.py [--prepare]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

BEIR_URLS = {
    "scifact": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
    "fiqa": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip",
    "nfcorpus": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
}
HOTPOT_URL = "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        print(f"exists: {dst}")
        return
    print(f"downloading: {url} -> {dst}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def main():
    ap = argparse.ArgumentParser(description="Download and verify BEIR + HotpotQA datasets for MongrelDB paper benchmarks.")
    ap.add_argument("--root", default=os.environ.get("MONGRELDB_BENCH_ROOT", str(Path(__file__).resolve().parent.parent)))
    ap.add_argument("--skip-hotpot", action="store_true", help="Skip HotpotQA distractor validation parquet (Round 1 Exp 1)")
    ap.add_argument("--skip-nfcorpus", action="store_true", help="Skip BEIR NFCorpus (held-out study split)")
    ap.add_argument("--prepare", action="store_true", help="Run code/prep_exp1.py and round2/code/prep.py after verification")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    r2_data = root / "round2/data"
    r2_meta_path = r2_data / "meta.json"
    exp1_meta_path = root / "data/exp1_meta.json"

    expected_beir = {}
    if r2_meta_path.is_file():
        for entry in json.loads(r2_meta_path.read_text(encoding="utf-8")):
            name = entry["source"].replace("BEIR ", "").strip().lower()
            expected_beir[name] = entry["zip_sha256"]

    datasets = ["scifact", "fiqa"] + ([] if args.skip_nfcorpus else ["nfcorpus"])
    for name in datasets:
        zp = r2_data / f"{name}.zip"
        download(BEIR_URLS[name], zp)
        actual = sha256_file(zp)
        if name in expected_beir:
            if actual != expected_beir[name]:
                sys.exit(f"SHA-256 mismatch for {zp}: got {actual}, expected {expected_beir[name]}")
            print(f"VERIFIED {zp.name}: {actual[:16]}... OK")
        else:
            print(f"DOWNLOADED {zp.name}: {actual[:16]}...")
        extract_dir = r2_data / name
        if not extract_dir.is_dir():
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(r2_data)
            print(f"EXTRACTED {extract_dir}")

    if not args.skip_hotpot:
        hp = root / "data/raw/hotpot_val.parquet"
        download(HOTPOT_URL, hp)
        actual = sha256_file(hp)
        if exp1_meta_path.is_file():
            exp_sha = json.loads(exp1_meta_path.read_text(encoding="utf-8"))["source_sha256"]
            if actual != exp_sha:
                sys.exit(f"SHA-256 mismatch for {hp}: got {actual}, expected {exp_sha}")
            print(f"VERIFIED {hp.name}: {actual[:16]}... OK")

    if args.prepare:
        env = dict(os.environ, MONGRELDB_BENCH_ROOT=str(root))
        py = sys.executable
        if not args.skip_hotpot:
            subprocess.run([py, str(root / "code/prep_exp1.py")], cwd=root, env=env, check=True)
        subprocess.run([py, str(root / "round2/code/prep.py")], cwd=root / "round2", env=env, check=True)
    print("PREP_BEIR_DATASETS_DONE")


if __name__ == "__main__":
    main()
