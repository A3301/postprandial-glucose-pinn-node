#!/usr/bin/env bash
# Reproduction of all S1 models (2026-11-27). Runs jobs in parallel, BIOMED_THREADS=3 per job
# (the published runs used 2-3 threads per job, S15). Logs: experiments/logs/repro/<job>.log
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
mkdir -p experiments/logs/repro
export BIOMED_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONWARNINGS=ignore PYTHONUTF8=1
JOBS=${JOBS:-9}

{
  for v in full ctxmod neural_ode; do for k in 0 1 2 3 4; do echo "hyb_${v}_$k repro/s1_hybrid_fixed.py --variant $v --fold $k"; done; done
  for a in lstm tcn transformer; do for k in 0 1 2 3 4; do echo "nn_${a}_$k repro/s1_baselines.py neural $a $k"; done; done
  echo "tabular repro/s1_baselines.py tabular"
  echo "arima repro/s1_baselines.py arima"
  echo "physio repro/s1_baselines.py physio"
  for v in no_physloss no_corr no_hyper no_static no_activity hba1c; do for k in 0 1 2 3 4; do
    echo "abl_${v}_$k repro/s1_hybrid_fixed.py --variant $v --fold $k --seeds 0 --cfg-from full"; done; done
} | xargs -P "$JOBS" -L 1 bash -c '
  name=$0
  if [ -f experiments/logs/repro/$name.done ]; then echo "skip $name (done)"; exit 0; fi
  start=$(date +%s)
  '"$PY"' -W ignore "$@" > experiments/logs/repro/$name.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && touch experiments/logs/repro/$name.done
  echo "$(date +%H:%M:%S) $name exit=$rc $(( $(date +%s) - start ))s" | tee -a experiments/logs/repro/_status.txt
'
echo "ALL DONE" | tee -a experiments/logs/repro/_status.txt
