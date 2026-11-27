#!/usr/bin/env bash
# Reproduction of the S3 (BIG IDEAs) and S4 (ShanghaiT2DM) models (2026-11-27), recorded configurations, no re-tuning.
# Same conventions as run_all_s1.sh: BIOMED_THREADS=3 per job, logs in experiments/logs/repro/<job>.log, .done markers.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
mkdir -p experiments/logs/repro
export BIOMED_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONWARNINGS=ignore PYTHONUTF8=1
JOBS=${JOBS:-10}
{
  for v in full ctxmod neural_ode; do echo "s3_hyb_$v repro/ext_reproduce.py s3 hybrid $v"; echo "s4_hyb_$v repro/ext_reproduce.py s4 hybrid $v"; done
  echo "s4_lstm repro/ext_reproduce.py s4 lstm"
  for a in lstm tcn transformer; do echo "s3_nn_$a repro/ext_reproduce.py s3 neural $a"; done
  echo "s3_physio repro/ext_reproduce.py s3 physio"
  echo "s4_physio repro/ext_reproduce.py s4 physio"
  echo "s3_tabular repro/ext_reproduce.py s3 tabular"
  echo "s3_arima repro/ext_reproduce.py s3 arima"
  echo "s4_tabular repro/ext_reproduce.py s4 tabular"
} | xargs -P "$JOBS" -L 1 bash -c '
  name=$0
  if [ -f experiments/logs/repro/$name.done ]; then echo "skip $name (done)"; exit 0; fi
  start=$(date +%s)
  '"$PY"' -W ignore "$@" > experiments/logs/repro/$name.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && touch experiments/logs/repro/$name.done
  echo "$(date +%H:%M:%S) $name exit=$rc $(( $(date +%s) - start ))s" | tee -a experiments/logs/repro/_status_ext.txt
'
echo "ALL DONE" | tee -a experiments/logs/repro/_status_ext.txt
