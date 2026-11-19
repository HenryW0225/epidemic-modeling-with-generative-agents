"""Join the shards of one schedule set, written at once on several GPUs (generate.py SHARD), into the set's file.

Every shard must hold the same people and places and the same prompt (tag); shard k holds people k, k+K, k+2K, ...
    COUNTY=sanilac python3 src/schedules/merge_shards.py counties/sanilac/schedules/sched_base.npy 4
"""
import json, sys
from pathlib import Path
import numpy as np

def main(outfile, K):
    out = Path(outfile); parts = [out.with_name(f"{out.stem}.s{k}of{K}.npy") for k in range(K)]
    metas = [json.load(open(str(p) + ".meta.json")) for p in parts]
    pops = [np.load(p.with_suffix(".pop.npz"), allow_pickle=True) for p in parts]
    assert all(m["shard"] == [k, K] for k, m in enumerate(metas)), "shard numbers do not match"
    assert len({m["tag"] for m in metas}) == 1, "the shards were written from different prompts"
    assert len({m["n"] for m in metas}) == 1 and len({m["draw"] for m in metas}) == 1
    a = pops[0]
    same = lambda x, y: np.array_equal(x, y, equal_nan=x.dtype.kind == "f")      # income is NaN in group quarters
    for b in pops[1:]:
        assert sorted(a.files) == sorted(b.files) and all(same(a[x], b[x]) for x in a.files), "different people"
    for key in ("model_revision", "vllm", "letters", "days"):        # two boxes: the same model and software
        assert len({json.dumps(m.get(key)) for m in metas}) == 1, f"shards differ in {key}"
    n = metas[0]["n"]; sched = None
    for k, p in enumerate(parts):
        s = np.load(p)
        if sched is None: sched = np.zeros_like(s)
        sched[k::K] = s[k::K]
    np.save(out, sched)
    np.savez_compressed(out.with_suffix(".pop.npz"), **{x: a[x] for x in a.files})
    bad = sorted(i for m in metas for i in m["bad"])
    keep = ("model", "model_revision", "draw", "vllm", "tag", "n", "letters", "days")
    meta = {**{x: metas[0][x] for x in keep}, "bad": bad, "n_bad": len(bad),
            "first_unparsed": sum(m["first_unparsed"] for m in metas),
            "resampled": {i: t for m in metas for i, t in m["resampled"].items()},
            "shards": [{x: m[x] for x in ("shard", "host", "gpu", "gpus", "hours", "max_seqs", "first_unparsed")} for m in metas],
            "population_file": out.with_suffix(".pop.npz").name}
    json.dump(meta, open(str(out) + ".meta.json", "w"))
    print(f"{out}: {n:,} people from {K} shards; {meta['first_unparsed']} re-asked, {len(bad)} still unreadable")

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
