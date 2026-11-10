#!/bin/bash
# Every experiment for both counties, from the saved schedules. About 4.5 hours on this laptop.
#     ./run_all.sh
# Each step writes counties/<county>/results/<step>.* and its log there; results/run_all.log
# records when it ran, the code version and the checksums of every input. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results counties/sanilac/results counties/huron/results
LOG=results/run_all.log
# XGBoost needs a native Python on this Mac (see README); elsewhere the usual python3 with xgboost
if [ -x .venv-xgb/bin/python ]; then XGB="arch -arm64 .venv-xgb/bin/python"; else XGB=python3; fi

{
  echo "run_all.sh started $(date '+%Y-%m-%d %H:%M %Z')"
  echo "git commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)$([ -n "$(git status --porcelain 2>/dev/null)" ] && echo ' (plus uncommitted changes)')"
  echo "python3 $(python3 -c 'import sys, numpy, scipy; print(sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__)'); xgboost $($XGB -c 'import xgboost; print(xgboost.__version__)')"
  echo "code (sha256):"; shasum -a 256 run_all.sh src/*.py src/schedules/* | sed 's/^/  /'
  echo "inputs (md5):"; md5 -r data/* counties/*/county.json counties/*/data/* counties/*/schedules/*.npy counties/*/schedules/*.npz | sed 's/^/  /'
} > $LOG

step() {   # step <county> <name> <command...>
  local c=$1 name=$2; shift 2
  local t0=$(date +%s)
  if COUNTY=$c "$@" > counties/$c/results/$name.log 2>&1; then
    echo "$(date '+%H:%M') $c $name done ($(( ($(date +%s) - t0) / 60 )) min)" | tee -a $LOG
  else
    echo "$(date '+%H:%M') $c $name FAILED, see counties/$c/results/$name.log" | tee -a $LOG; exit 1
  fi
}

# the main run for both counties first, then the checks
for c in sanilac huron; do
  step $c calibrate_risk python3 src/calibrate_risk.py      # each place's risk, from measured attack rates
  step $c run_experiment python3 src/run_experiment.py      # fit the agent model and SEIR, forecast
  step $c xgb $XGB src/xgb.py                               # XGBoost
  step $c diagnose python3 src/diagnose.py                  # where and who, and what the agents changed
done
for c in sanilac huron; do
  step $c check_sar python3 src/check_sar.py
  step $c check_seir_params python3 src/check_seir_params.py
  step $c check_start python3 src/check_start.py
  step $c check_place_split python3 src/check_place_split.py
  step $c check_fit_scale python3 src/check_fit_scale.py
done
python3 src/figures.py > results/figures.log 2>&1
python3 src/summarize.py >> results/figures.log 2>&1
echo "$(date '+%H:%M') all done: results/RESULTS.md" | tee -a $LOG
