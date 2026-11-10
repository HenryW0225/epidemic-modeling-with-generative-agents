#!/bin/bash
# How a county's schedules were made (counties/<county>/schedules), on a box with 2 GPUs
# (vast.ai, 2 x RTX 4090; Qwen2.5-32B-Instruct-AWQ served with vLLM). Not needed to run the
# experiments: the schedules are saved. From the project folder, on the GPU box:
#     COUNTY=sanilac bash src/schedules/run_on_gpu.sh
# 1. gate: the same 400 people under the fall 2020 situation (GPU 0) and the Nov 18 one (GPU 1),
#    checked by gate.py; then a pause for a human review (touch GO to start, STOP to stop)
# 2. the two full runs in parallel, one schedule set per resident under each situation
# 3. anyone whose answer could not be parsed is re-sampled with the same prompt (retry_bad.py)
# The log of each county's actual run is counties/<county>/schedules/chain.log.
set -u
cd "$(dirname "$0")/../.."
C=counties/$COUNTY; S=$C/schedules; M=Qwen/Qwen2.5-32B-Instruct-AWQ
N=$(python -c "import json; print(json.load(open('$C/county.json'))['population'])")
log(){ echo "[$(date -u +%H:%M)] $*" | tee -a $S/chain.log; }

log "gate: 400 people, fall 2020 (GPU 0) and Nov 18 (GPU 1)"
CUDA_VISIBLE_DEVICES=0 python src/schedules/generate.py 400 $M $S/gate/gate_base.npy $C/data/situation_fall2020.txt > $S/gate_base.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python src/schedules/generate.py 400 $M $S/gate/gate_pol.npy $C/data/situation_nov18.txt > $S/gate_pol.log 2>&1 &
wait
python src/schedules/gate.py $S/gate/gate_base.npy baseline >> $S/chain.log 2>&1 || { log "GATE FAILED - stopping"; exit 1; }
[ -f $S/gate/gate_pol.npy ] || { log "Nov 18 gate run failed - stopping"; exit 1; }
log "gate passed; waiting up to 45 min for a review (touch GO to start, STOP to stop)"
for i in $(seq 1 270); do [ -f GO ] && break; [ -f STOP ] && { log "stopped after review"; exit 1; }; sleep 10; done

log "full runs: fall 2020 (GPU 0) and Nov 18 (GPU 1), $N people each"
CUDA_VISIBLE_DEVICES=0 python src/schedules/generate.py $N $M $S/sched_base.npy $C/data/situation_fall2020.txt > $S/gen_base.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python src/schedules/generate.py $N $M $S/sched_pol.npy $C/data/situation_nov18.txt > $S/gen_pol.log 2>&1 &
wait
[ -f $S/sched_base.npy ] && [ -f $S/sched_pol.npy ] || { log "a full run failed - see gen_base.log / gen_pol.log"; exit 1; }
python -c "
import numpy as np
a, b = np.load('$S/sched_base.pop.npz', allow_pickle=True), np.load('$S/sched_pol.pop.npz', allow_pickle=True)
print('populations identical:', all(np.array_equal(a[k], b[k]) for k in a.files))" | tee -a $S/chain.log

log "re-sampling unparsed people"
CUDA_VISIBLE_DEVICES=0 python src/schedules/retry_bad.py $S/sched_base.npy $C/data/situation_fall2020.txt > $S/retry_base.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python src/schedules/retry_bad.py $S/sched_pol.npy $C/data/situation_nov18.txt > $S/retry_pol.log 2>&1 &
wait
grep -h "re-sampled\|nothing to retry\|Traceback" $S/retry_base.log $S/retry_pol.log | tee -a $S/chain.log
python -c "
import json
for f in ('$S/sched_base.npy.meta.json', '$S/sched_pol.npy.meta.json'):
    print(f, 'unparsed left:', json.load(open(f))['n_bad'])" 2>&1 | tee -a $S/chain.log
log "ALL DONE"
