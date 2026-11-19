#!/bin/bash
# How the schedules were made: for each county two sets, one per situation, with the same people, places, rules,
# model and settings; only the situation differs (counties/<county>/data/situation_*.txt). Each set twice: draw 1 and
# draw 2, the same prompts with other sampling seeds.
#     fall2020   autumn 2020, before the order    -> sched_base.npy  (draw 2: sched_base_d2.npy)
#     nov18      Michigan's Nov 18 order           -> sched_pol.npy   (draw 2: sched_pol_d2.npy)
# Written on 4 GPUs at once (2 boxes, 2 x RTX 4090 48 GB each; vLLM 0.32.0 on torch 2.13.0+cu130), every set split
# into 4 shards, one per GPU (generate.py SHARD). Not needed to run the experiments: the schedules are saved.
# From the project folder on each box (PY: the Python with vLLM):
#     MODE=gate   PY=/venv/vllm/bin/python MODEL=Qwen/Qwen3.8-27B-FP8 bash src/schedules/run_on_gpu.sh
#                 Sanilac's first 1,000 people under both situations, checked by gate.py; stops for review
#     MODE=shards SHARD0=0 SHARDS=4 ... bash src/schedules/run_on_gpu.sh     (the other box: SHARD0=2)
#                 this box's GPUs write shards SHARD0, SHARD0+1 of every set, draw 1 first
#     MODE=merge  SHARDS=4 ... bash src/schedules/run_on_gpu.sh
#                 once every shard is on one box: join them (merge_shards.py) and check every set has the same people
# The log is counties/<county>/schedules/chain.log.
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-python}; M=${MODEL:-Qwen/Qwen3.8-27B-FP8}; MODE=${MODE:?set MODE to gate, shards or merge}
export HF_HUB_OFFLINE=1          # only the model files already on the box: one model revision for every set
mkdir -p counties/sanilac/schedules/gate counties/huron/schedules
log(){ local l="[$(date -u '+%m-%d %H:%M')] $*" k; echo "$l"; for k in sanilac huron; do echo "$l" >> counties/$k/schedules/chain.log; done; }
gen(){   # gen <gpu> <county> <situation> <output> <draw> <shard k/K> [limit]
  CUDA_VISIBLE_DEVICES=$1 TP=1 DRAW=$5 SHARD=$6 COUNTY=$2 MAX_SEQS=${MAX_SEQS:-128} \
    $PY src/schedules/generate.py $M $4 counties/$2/data/situation_$3.txt ${7:-} > ${4%.npy}.log 2>&1
}
SETS="sanilac:fall2020:sched_base sanilac:nov18:sched_pol huron:fall2020:sched_base huron:nov18:sched_pol"

if [ "$MODE" = gate ]; then
  REV=$($PY -c "import huggingface_hub; print(huggingface_hub.snapshot_download('$M', local_files_only=True).rstrip('/').split('/')[-1])") \
    || { echo "model $M is not on this box"; exit 1; }
  log "model $M (revision $REV), vLLM $($PY -c 'import vllm; print(vllm.__version__)')"
  for c in sanilac huron; do
    COUNTY=$c $PY src/schedules/check_profiles.py >> counties/$c/schedules/chain.log 2>&1 \
      || { log "profile check failed for $c - stopping"; exit 1; }
  done
  log "profile check: every profile in both counties holds every rule"
  ( gen 0 sanilac fall2020 counties/sanilac/schedules/gate/gate_base.npy 1 0/1 1000 ) &
  ( gen 1 sanilac nov18 counties/sanilac/schedules/gate/gate_pol.npy 1 0/1 1000 ) &
  wait
  for o in base pol; do COUNTY=sanilac $PY src/schedules/gate.py counties/sanilac/schedules/gate/gate_$o.npy "sanilac $o"; done
  log "gate written to counties/sanilac/schedules/gate/GATE_REPORT.txt; stopping for review"
elif [ "$MODE" = shards ]; then
  K=${SHARDS:?}; S0=${SHARD0:?}
  for c in sanilac huron; do
    COUNTY=$c $PY src/schedules/check_profiles.py >> counties/$c/schedules/chain.log 2>&1 \
      || { log "profile check failed for $c - stopping"; exit 1; }
  done
  log "model $M, this box writes shards $S0 and $((S0 + 1)) of $K"
  for q in 0 1; do
    ( k=$((S0 + q))
      for d in 1 2; do sfx=$([ $d = 1 ] && echo "" || echo "_d2")
        for j in $SETS; do IFS=: read c s o <<< "$j"
          log "start $c $s draw $d shard $k/$K (GPU $q)"
          gen $q $c $s counties/$c/schedules/$o$sfx.s${k}of$K.npy $d $k/$K
          log "end $c $s draw $d shard $k/$K"
        done
      done ) &
  done
  wait
  log "shards $S0 and $((S0 + 1)) done"
elif [ "$MODE" = merge ]; then
  K=${SHARDS:?}
  for d in 1 2; do sfx=$([ $d = 1 ] && echo "" || echo "_d2")
    for j in $SETS; do IFS=: read c s o <<< "$j"
      COUNTY=$c $PY src/schedules/merge_shards.py counties/$c/schedules/$o$sfx.npy $K >> counties/$c/schedules/chain.log 2>&1 \
        || { log "merge failed: $c $o$sfx"; exit 1; }
      $PY -c "
import numpy as np, sys
a, b = np.load('counties/$c/schedules/sched_base.pop.npz', allow_pickle=True), np.load('counties/$c/schedules/$o$sfx.pop.npz', allow_pickle=True)
same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == 'f') for k in a.files)
print('$c $o$sfx: same people and places as sched_base:', same); sys.exit(0 if same else 1)" >> counties/$c/schedules/chain.log 2>&1 \
        || { log "$c $o$sfx has different people - stopping"; exit 1; }
      log "merged $c $o$sfx"
    done
  done
  log "ALL DONE"
fi
