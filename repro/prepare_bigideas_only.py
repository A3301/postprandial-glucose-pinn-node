"""Reproduction driver (2026-11-27): copy + verify + extract only the BIG IDEAs archive (S3).

Unmodified src/prepare_raw.py logic; the read-only archive is read from ../archives, nothing under ARCHIVES is written.
Result: docs/archive_extraction_bigideas.json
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
    res = prepare_raw.process("big-ideas-glycemic-wearable_1.1.3", "big-ideas-glycemic-wearable_1.1.3.zip")
    (ROOT / "docs" / "archive_extraction_bigideas.json").write_text(json.dumps({"datasets": [res]}, indent=2),
                                                                encoding="utf-8")
    sys.exit(2 if (res["sums_bad"] or res["sums_missing"]) else 0)
