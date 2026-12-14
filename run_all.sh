#!/bin/bash
# Every experiment for both counties, from the saved schedules (both draws): several hours on a box with 40+ CPU cores,
# most of it the checks.
#     ./run_all.sh
# Each county step writes its output and log to counties/<county>/results/ (figures.py and summarize.py: results/); results/run_all.log
# records when it ran, the code version and the checksums of every input. Stops at the first failure.
# One county at a time, with the same results (every step is seeded and per county): COUNTIES=sanilac FIGURES=0 ./run_all.sh,
# then COUNTIES=huron ./run_all.sh; a run of one county adds to results/run_all.log, a run of both starts it afresh.
set -euo pipefail
cd "$(dirname "$0")"
COUNTIES=${COUNTIES:-"sanilac huron"}; FIGURES=${FIGURES:-1}
mkdir -p results counties/sanilac/results counties/huron/results
LOG=results/run_all.log
[ "$COUNTIES" = "sanilac huron" ] && : > $LOG
# XGBoost needs a native Python on this Mac (see README); elsewhere the usual python3 with xgboost, or XGB=<python>
if [ -n "${XGB:-}" ]; then :; elif [ -x .venv-xgb/bin/python ]; then XGB="arch -arm64 .venv-xgb/bin/python"; else XGB=python3; fi
md5r(){ if command -v md5 > /dev/null; then md5 -r "$@"; else md5sum "$@"; fi; }   # macOS md5, Linux md5sum

{
  echo "run_all.sh started $(date '+%Y-%m-%d %H:%M %Z'), counties: $COUNTIES"
  echo "git commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)$([ -n "$(git status --porcelain 2>/dev/null)" ] && echo ' (plus uncommitted changes)')"
  echo "python3 $(python3 -c 'import sys, numpy, scipy; print(sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__)'); xgboost $($XGB -c 'import xgboost; print(xgboost.__version__)')"
  # files only: a folder (data/atus2020, __pycache__) would stop the script here
  echo "code (sha256):"; shasum -a 256 run_all.sh $(find src -type f \( -name "*.py" -o -name "*.sh" \) | sort) | sed 's/^/  /'
  echo "inputs (md5):"; md5r $(find data $(for c in $COUNTIES; do echo counties/$c/data; done) -type f ! -name ".*" | sort) \
    $(for c in $COUNTIES; do echo counties/$c/county.json; ls counties/$c/schedules/sched_{base,pol}{,_d2}.{npy,pop.npz} 2>/dev/null; done) | sed 's/^/  /'
} >> $LOG

step() {   # step <county> <name> <command...>
  local c=$1 name=$2; shift 2
  local t0=$(date +%s)
  if COUNTY=$c "$@" > counties/$c/results/$name.log 2>&1; then
    echo "$(date '+%H:%M') $c $name done ($(( ($(date +%s) - t0) / 60 )) min)" | tee -a $LOG
  else
    echo "$(date '+%H:%M') $c $name FAILED, see counties/$c/results/$name.log" | tee -a $LOG; exit 1
  fi
}

# the main run for both counties first, then the stability run, the checks, and the second draw (STEPS=d2: only that)
if [ "${STEPS:-all}" = all ]; then
for c in $COUNTIES; do
  step $c calibrate_risk python3 src/calibrate_risk.py      # each place's risk, from measured attack rates
  step $c run_experiment python3 src/run_experiment.py      # fit the agent model and SEIR, forecast
  step $c xgb $XGB src/xgb.py                               # XGBoost
  step $c diagnose python3 src/diagnose.py                  # where and who, and what the agents changed
done
for c in $COUNTIES; do                                      # stability: other seeds (other people infected at the start,
  step $c run_experiment_seeds100 env SEED0=100 python3 src/run_experiment.py   # other coworkers, friends, places)
done
for c in $COUNTIES; do                                      # the old test: version 1's fit window (fitted to Nov 17,
  step $c run_experiment_fit1118 env FIT_END=2020-11-18 python3 src/run_experiment.py   # forecasting the 5 weeks from
  step $c xgb_fit1118 env FIT_END=2020-11-18 $XGB src/xgb.py                            # the order)
done
for c in $COUNTIES; do                                      # the season (season.py), tried and not kept: on both tests
  step $c run_experiment_season env SEASON=1 python3 src/run_experiment.py
  step $c run_experiment_season_fit1118 env SEASON=1 FIT_END=2020-11-18 python3 src/run_experiment.py
done
for c in $COUNTIES; do                                      # without the infections from outside (outside.py): the people
  step $c run_experiment_nooutside env OUTSIDE=0 python3 src/run_experiment.py   # we do not simulate as infectious as the
  step $c run_experiment_nooutside_fit1118 env OUTSIDE=0 FIT_END=2020-11-18 python3 src/run_experiment.py   # county's own
done                                                        # (version 2), on both tests
for c in $COUNTIES; do
  step $c check_sar python3 src/check_sar.py
  step $c check_seir_params python3 src/check_seir_params.py
  step $c check_start python3 src/check_start.py
  step $c check_place_split python3 src/check_place_split.py
  step $c check_fit_scale python3 src/check_fit_scale.py
done
fi
if [ "${D2:-1}" = 1 ]; then                                  # stability: the second draw of the schedules (last: written
  for c in $COUNTIES; do                                    # last; D2=0 leaves it for a later run with STEPS=d2)
    step $c calibrate_risk_d2 env DRAW=2 python3 src/calibrate_risk.py
    step $c run_experiment_d2 env DRAW=2 python3 src/run_experiment.py
  done
fi
[ "$FIGURES" = 1 ] || { echo "$(date '+%H:%M') $COUNTIES done; figures when every county is done" | tee -a $LOG; exit 0; }
python3 src/figures.py > results/figures.log 2>&1
python3 src/summarize.py >> results/figures.log 2>&1
echo "$(date '+%H:%M') all done: results/RESULTS.md" | tee -a $LOG
