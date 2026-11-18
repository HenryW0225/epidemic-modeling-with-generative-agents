#!/bin/bash
# How the schedules were made: for each county two sets, one per situation, with the same people, rules, model and
# settings; only the situation differs (counties/<county>/data/situation_*.txt):
#     fall2020        autumn 2020, before the order                         -> sched_base.npy
#     nov18           after reading Michigan's Nov 18 order                  -> sched_pol.npy
# On a box with 2 GPUs (vast.ai, 2 x RTX 4090 with 48 GB each; vLLM 0.32.0 on torch 2.13.0+cu130). Not needed to run
# the experiments: the schedules are saved. From the project folder on the box (PY: the Python with vLLM; TP: GPUs
# per model copy, 1 or 2; MAX_SEQS: answers written at once, which changes speed, not what the model writes):
#     PY=/venv/vllm/bin/python MODEL=Qwen/Qwen3.8-27B-FP8 TP=1 MAX_SEQS=128 bash src/schedules/run_on_gpu.sh
# 1. gate: Sanilac's 1,000 test people under both situations, checked by gate.py; the fall set is also scored
#    against the fall 2020 time-use diaries on the laptop (compare_atus.py); then a pause for a human review
#    (touch GO to go on, STOP to stop)
# 2. the four full runs
# 3. every population file must equal the county's first one (the same people), and anyone whose answer could not
#    be parsed is re-sampled with the same prompt, up to 30 tries (retry_bad.py)
# The log is counties/<county>/schedules/chain.log (the same lines in both counties).
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-python}; M=${MODEL:?set MODEL}; TP=${TP:-1}
export HF_HUB_OFFLINE=1          # only the model files already on the box: one model revision for every set
REV=$($PY -c "import huggingface_hub; print(huggingface_hub.snapshot_download('$M', local_files_only=True).rstrip('/').split('/')[-1])") \
  || { echo "model $M is not on this box"; exit 1; }
SITUATIONS="fall2020:sched_base nov18:sched_pol"
# SKIP_GATE=1 reuses a gate already run and reviewed (as for the final sets, 2026-11-15)
# k, not c: a loop variable here would overwrite the county of the job being run (found 2026-11-12, before any real set)
log(){ local l="[$(date -u '+%m-%d %H:%M')] $*" k; echo "$l"; for k in sanilac huron; do echo "$l" >> counties/$k/schedules/chain.log; done; }
pop_n(){ $PY -c "import json; print(json.load(open('counties/$1/county.json'))['population'])"; }
gen(){   # gen <gpus> <county> <situation> <n people> <output>
  CUDA_VISIBLE_DEVICES=$1 TP=$TP COUNTY=$2 $PY src/schedules/generate.py $4 $M $5 counties/$2/data/situation_$3.txt \
    > counties/$2/schedules/gen_$(basename $5 .npy).log 2>&1
}
run_jobs(){   # run_jobs <job>... where a job is county:situation:output:n ; two queues on two GPUs, or one on both
  if [ "$TP" = 2 ]; then
    for j in "$@"; do IFS=: read c s o n <<< "$j"; log "start $c $s (GPUs 0,1)"; gen 0,1 $c $s $n $o; log "end $c $s"; done
  else
    local q0=() q1=() k=0
    for j in "$@"; do if [ $((k % 2)) = 0 ]; then q0+=("$j"); else q1+=("$j"); fi; k=$((k + 1)); done
    ( for j in "${q0[@]}"; do IFS=: read c s o n <<< "$j"; log "start $c $s (GPU 0)"; gen 0 $c $s $n $o; log "end $c $s"; done ) &
    ( for j in "${q1[@]}"; do IFS=: read c s o n <<< "$j"; log "start $c $s (GPU 1)"; gen 1 $c $s $n $o; log "end $c $s"; done ) &
    wait
  fi
}

log "model $M (revision $REV), vLLM $($PY -c 'import vllm; print(vllm.__version__)'), $TP GPU(s) per copy, MAX_SEQS ${MAX_SEQS:-default}"
# 0. every person's profile checked against their record before anything is generated (check_profiles.py)
for c in sanilac huron; do
  COUNTY=$c $PY src/schedules/check_profiles.py >> counties/$c/schedules/chain.log 2>&1 \
    || { log "profile check failed for $c - stopping (counties/$c/schedules/chain.log)"; exit 1; }
done
log "profile check: every profile in both counties holds every rule"
if [ "${SKIP_GATE:-0}" = 1 ]; then
  for st in $SITUATIONS; do o=${st##*:}; f=counties/sanilac/schedules/gate/gate_${o#sched_}.npy
    [ -f $f ] || { log "SKIP_GATE: $f missing - stopping"; exit 1; }; done
  log "gate: reusing the gate already run and reviewed (SKIP_GATE=1)"
else
log "gate: Sanilac's 1,000 test people under each situation"
mkdir -p counties/sanilac/schedules/gate
jobs=(); for st in $SITUATIONS; do s=${st%%:*}; o=${st##*:}; jobs+=("sanilac:$s:counties/sanilac/schedules/gate/gate_${o#sched_}.npy:1000"); done
run_jobs "${jobs[@]}"
for st in $SITUATIONS; do o=${st##*:}; f=counties/sanilac/schedules/gate/gate_${o#sched_}.npy
  [ -f $f ] || { log "gate $f missing - stopping"; exit 1; }
  COUNTY=sanilac $PY src/schedules/gate.py $f "${st%%:*}" >> counties/sanilac/schedules/chain.log 2>&1; log "gate ${st%%:*}: exit $? (0 = PASS)"
done
log "gate done; waiting up to 12 hours for a review (touch GO to go on, STOP to stop)"
for i in $(seq 1 4320); do [ -f GO ] && break; [ -f STOP ] && { log "stopped after review"; exit 1; }; sleep 10; done
[ -f GO ] || { log "no review - stopping"; exit 1; }
fi

log "full runs: $SITUATIONS"
jobs=(); for c in sanilac huron; do N=$(pop_n $c); for st in $SITUATIONS; do jobs+=("$c:${st%%:*}:counties/$c/schedules/${st##*:}.npy:$N"); done; done
run_jobs "${jobs[@]}"

for c in sanilac huron; do S=counties/$c/schedules
  for st in $SITUATIONS; do o=${st##*:}
    [ -f $S/$o.npy ] || { log "$c $o missing - stopping"; exit 1; }
    $PY -c "
import numpy as np
a, b = np.load('$S/sched_base.pop.npz', allow_pickle=True), np.load('$S/$o.pop.npz', allow_pickle=True)
print('$c $o: same people as sched_base:', a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files))" \
      | tee -a $S/chain.log | grep -q True || { log "$c $o: population differs - stopping"; exit 1; }
  done
done

log "re-sampling unparsed people"
for c in sanilac huron; do S=counties/$c/schedules
  for st in $SITUATIONS; do s=${st%%:*}; o=${st##*:}
    CUDA_VISIBLE_DEVICES=0,1 TP=$TP COUNTY=$c $PY src/schedules/retry_bad.py $S/$o.npy counties/$c/data/situation_$s.txt 30 > $S/retry_$o.log 2>&1
    grep -h "re-sampled\|nothing to retry\|Traceback" $S/retry_$o.log | tee -a $S/chain.log
    $PY -c "import json; print('$c $o unparsed left:', json.load(open('$S/$o.npy.meta.json'))['n_bad'])" | tee -a $S/chain.log
  done
done
log "ALL DONE"
