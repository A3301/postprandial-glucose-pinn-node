"""Reproduction driver (2026-11-27): copy + verify + extract only the CGMacros archive.

Uses the unmodified src/prepare_raw.py logic. The read-only source archives live one level above the
project root (../archives), so ARCHIVES is pointed there; nothing under ARCHIVES is written.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_raw  # noqa: E402

prepare_raw.ARCHIVES = ROOT.parent / "archives"

if __name__ == "__main__":
    res = prepare_raw.process("cgmacros_1.0.0", "cgmacros_1.0.0.zip")
    out = ROOT / "docs" / "archive_extraction_cgmacros.json"
    out.write_text(json.dumps({"datasets": [res]}, indent=2), encoding="utf-8")
    sys.exit(2 if (res["sums_bad"] or res["sums_missing"]) else 0)
