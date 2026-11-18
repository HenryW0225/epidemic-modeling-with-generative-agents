"""Re-sample the few people whose schedule could not be parsed (for example when the answer ran
past the token limit). Without this they would stay all zeros, i.e. at home all day, every day.

Same population, prompt, schema and sampling as generate.py; the first parseable answer is kept,
as it is for everyone else. Nothing is edited. The meta file records who was re-sampled.

    COUNTY=sanilac python src/schedules/retry_bad.py counties/sanilac/schedules/sched_pol.npy counties/sanilac/data/situation_nov18.txt
"""
import collections, json, sys
from pathlib import Path
import numpy as np
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]   # schedules/ and src/
import generate as G, pums, profiles

def main(path, situation_file, tries=5):
    path = Path(path); meta_f = Path(str(path) + ".meta.json")
    meta = json.load(open(meta_f)); sched = np.load(path)
    bad = [int(i) for i in meta["bad"]]
    assert meta["n_bad"] == len(bad), "meta lists fewer unparsed people than it counts"
    if not bad: print(f"{path}: nothing to retry"); return
    situation = open(situation_file).read().strip()           # exactly as generate.py reads it
    pop = pums.load(target=meta["n"])                          # the same deterministic population
    saved = np.load(path.with_suffix(".pop.npz"), allow_pickle=True)
    assert all(np.array_equal(pop[k], saved[k]) for k in saved.files if k in pop and k not in ("job", "commute")), \
        "population differs from the one the schedules were generated for"
    by = collections.defaultdict(list)
    for i, h in enumerate(pop["hid"]): by[int(h)].append(i)

    def prompt(i):                                             # as in generate.main
        ages = [int(pop["age"][i])] + [int(pop["age"][j]) for j in by[int(pop["hid"][i])] if j != i]
        txt = profiles.text(pop, i, ages)
        if situation: txt = txt + "\n\n" + situation
        return chat(G.SYS, txt)

    llm, chat, _ = G.load_llm(meta["model"])
    todo, attempts = list(bad), {}
    for t in range(1, tries + 1):
        if not todo: break
        sps = [SamplingParams(temperature=0.9, top_p=0.95, max_tokens=3400,
                              structured_outputs=StructuredOutputsParams(json=G.schema_for(pop, i))) for i in todo]
        out = llm.generate([prompt(i) for i in todo], sps); left = []
        for i, o in zip(todo, out):
            try:
                rows = G.parse(o.outputs[0].text, bool(pop["student"][i]))
            except Exception:
                print(f"  person {i}: try {t} unparsed (finish: {o.outputs[0].finish_reason})"); left.append(i); continue
            sched[i] = rows; attempts[i] = t
        todo = left
    np.save(path, sched)
    # a later pass adds to the record of earlier ones: who was re-sampled, and on which try of which pass
    passes = meta.get("retry_passes") or ([{"resampled": meta["resampled"], "tries": tries}] if "resampled" in meta else [])
    passes.append({"resampled": {str(i): a for i, a in attempts.items()}, "tries": tries, "still_unparsed": todo})
    meta.update(bad=todo, n_bad=len(todo), retry_passes=passes,
                resampled={**meta.get("resampled", {}), **{str(i): a for i, a in attempts.items()}})
    json.dump(meta, open(meta_f, "w"))
    print(f"{path}: re-sampled {len(attempts)} of {len(bad)} ({attempts}); still unparsed: {todo}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:4]))     # optional: tries (default 5)
