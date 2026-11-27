#!/usr/bin/env bash
# S4 hybrids with 2 threads per job: the published S4 run used 2 threads (S4 XGBoost and LSTM reproduce bit-exactly,
# with identical epochs, only at BIOMED_THREADS=2; 3 threads gives 39.31 / 44.56 instead of 39.57 / 46.56).
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export BIOMED_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore PYTHONUTF8=1
for v in full ctxmod neural_ode; do echo "s4_hyb_$v repro/ext_reproduce.py s4 hybrid $v"; done | xargs -P 3 -L 1 bash -c '
  name=$0; start=$(date +%s)
  '"$PY"' -W ignore "$@" > experiments/logs/repro/$name.log 2>&1
  rc=$?; [ $rc -eq 0 ] && touch experiments/logs/repro/$name.done
  echo "$(date +%H:%M:%S) $name (2 threads) exit=$rc $(( $(date +%s) - start ))s" | tee -a experiments/logs/repro/_status_ext.txt
'
echo "S4 HYBRIDS DONE" | tee -a experiments/logs/repro/_status_ext.txt
