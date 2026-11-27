#!/usr/bin/env bash
# BIG IDEAs raw preparation for the S3 reproduction (2026-11-27): copy/verify/extract -> 1-min Parquet -> windows.
set -eu
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONUTF8=1 PYTHONWARNINGS=ignore
ARCH="${ARCHIVED_PROCESSED_DIR:-}"   # optional: archived processed copy to compare with
L=experiments/logs/repro
date +"%H:%M:%S start prepare_raw"; $PY -W ignore repro/prepare_bigideas_only.py > $L/bi_prepare_raw.log 2>&1
date +"%H:%M:%S start bigideas_to_parquet"; $PY -W ignore src/bigideas_to_parquet.py > $L/bi_to_parquet.log 2>&1
date +"%H:%M:%S start prep windows"; $PY -W ignore repro/prep_bigideas_only.py "$ARCH" > $L/bi_prep_windows.log 2>&1
date +"%H:%M:%S BIG IDEAs prep done"
