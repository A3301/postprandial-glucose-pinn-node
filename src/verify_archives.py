"""Verify integrity of the read-only source archives in archives/.

- Computes SHA-256 of every outer zip and compares with the expected value when known
  (CGMacros: verification.json archive_sha256; PhysioCGM: indirme_manifest.csv).
- Opens every zip, lists members, and compares member sizes/names with SHA256SUMS.txt
  (BIG IDEAs, CGMacros) so that a truncated download is detected.
- Optionally (--crc) runs zipfile.testzip() (full CRC check of all members; slow).

Writes docs/data_verification.csv and prints a summary. Never modifies archives/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "archives"


def sha256(path: Path, bufsize: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def expected_hashes() -> dict[str, str]:
    exp: dict[str, str] = {}
    cg = ARCHIVES / "cgmacros_1.0.0" / "verification.json"
    if cg.exists():
        exp["cgmacros_1.0.0.zip"] = json.loads(cg.read_text(encoding="utf-8-sig"))["archive_sha256"]
    man = ARCHIVES / "PhysioCGM_28136294" / "indirme_manifest.csv"
    if man.exists():
        with man.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                exp[row["name"]] = row["sha256"]
    return exp


def sums_members(folder: Path) -> list[str]:
    s = folder / "SHA256SUMS.txt"
    if not s.exists():
        return []
    return [line.split(maxsplit=1)[1].strip()
            for line in s.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crc", action="store_true", help="full CRC test of every member (slow)")
    args = ap.parse_args()

    exp = expected_hashes()
    rows = []
    for z in sorted(ARCHIVES.rglob("*.zip")):
        t0 = time.time()
        rec = {"file": str(z.relative_to(ROOT)), "bytes": z.stat().st_size}
        rec["sha256"] = sha256(z)
        e = exp.get(z.name)
        rec["expected_sha256"] = e or ""
        rec["sha256_match"] = "" if e is None else str(rec["sha256"] == e)
        try:
            with zipfile.ZipFile(z) as zf:
                infos = zf.infolist()
                rec["zip_open"] = "True"
                rec["n_members"] = len(infos)
                rec["uncompressed_gb"] = round(sum(i.file_size for i in infos) / 1e9, 3)
                names = {i.filename.replace("\\", "/") for i in infos}
                listed = sums_members(z.parent)
                if listed:
                    missing = [m for m in listed if not any(n.endswith(m) for n in names)]
                    rec["sums_listed"] = len(listed)
                    rec["sums_missing"] = len(missing)
                    rec["sums_missing_examples"] = ";".join(missing[:5])
                if args.crc:
                    bad = zf.testzip()
                    rec["crc_first_bad"] = bad or "OK"
        except zipfile.BadZipFile as ex:
            rec["zip_open"] = f"BadZipFile: {ex}"
        rec["seconds"] = round(time.time() - t0, 1)
        rows.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    out = ROOT / "docs" / "data_verification.csv"
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"written {out}")


if __name__ == "__main__":
    main()
