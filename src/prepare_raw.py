"""Phase 0 step 5: copy source zips from read-only archives/ to data/raw/, verify, extract.

For each dataset:
  1. copy the outer zip to data/raw/<dataset>/ (skip if an identical copy exists)
  2. verify the copy's SHA-256 equals the source's
  3. extract into data/raw/<dataset>/extracted/
  4. extract nested zips (CGMacros inner archive)
  5. verify extracted files against the dataset's SHA256SUMS.txt
Writes docs/archive_extraction.json. Never modifies archives/.

PhysioCGM is NOT extracted here: its 10 archives expand to ~140 GB (see docs/data_verification.csv),
more than the available disk. It is optional (task G3) and will be streamed from the zips if approved.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "archives"
RAW = ROOT / "data" / "raw"

DATASETS = {
    "cgmacros_1.0.0": "cgmacros_1.0.0.zip",
    "big-ideas-glycemic-wearable_1.1.3": "big-ideas-glycemic-wearable_1.1.3.zip",
}


def sha256(path: Path, bufsize: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def process(ds: str, zname: str) -> dict:
    src = ARCHIVES / ds / zname
    dst_dir = RAW / ds
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / zname
    src_hash = sha256(src)
    if not (dst.exists() and dst.stat().st_size == src.stat().st_size and sha256(dst) == src_hash):
        log(f"copy {src.name}")
        shutil.copy2(src, dst)
    dst_hash = sha256(dst)
    if dst_hash != src_hash:
        raise RuntimeError(f"copy hash mismatch for {ds}")
    log(f"copy verified {ds}")

    out = dst_dir / "extracted"
    out.mkdir(exist_ok=True)
    log(f"extract {zname}")
    with zipfile.ZipFile(dst) as zf:
        zf.extractall(out)
    for inner in list(out.rglob("*.zip")):
        log(f"extract nested {inner.name}")
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(inner.parent / inner.stem)

    sums = ARCHIVES / ds / "SHA256SUMS.txt"
    checked, bad, missing = 0, [], []
    if sums.exists():
        files = {p.relative_to(out).as_posix(): p for p in out.rglob("*") if p.is_file()}
        for line in sums.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            h, rel = line.split(maxsplit=1)
            rel = rel.strip()
            match = [p for k, p in files.items() if k == rel or k.endswith("/" + rel)]
            if not match:
                missing.append(rel)
                continue
            checked += 1
            if sha256(match[0]) != h.lower():
                bad.append(rel)
    n_files = sum(1 for p in out.rglob("*") if p.is_file())
    size_gb = round(sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9, 3)
    res = {"dataset": ds, "zip_sha256": dst_hash, "extracted_files": n_files, "extracted_gb": size_gb,
           "sums_checked": checked, "sums_bad": bad, "sums_missing": missing}
    log(json.dumps(res))
    return res


def main() -> None:
    results = []
    for ds, z in DATASETS.items():
        results.append(process(ds, z))
    free_gb = round(shutil.disk_usage(ROOT).free / 1e9, 1)
    report = {"datasets": results, "disk_free_gb_after": free_gb,
              "physiocgm": "not extracted (~140 GB uncompressed); optional G3, stream from zip if approved"}
    (ROOT / "docs" / "archive_extraction.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"done, free disk {free_gb} GB")
    if any(r["sums_bad"] or r["sums_missing"] for r in results):
        sys.exit(2)


if __name__ == "__main__":
    main()
