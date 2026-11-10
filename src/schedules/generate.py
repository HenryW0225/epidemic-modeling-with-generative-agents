"""Generate one daily schedule set per person with a local LLM.

Per person: 4 day types x 4 health states. Each day is written as an ordered list of
stretches, each a place and a length in minutes (the model follows lengths well, clock
times less so, and it costs about half the tokens of a 48-item array). We turn them into
48 half-hour blocks ourselves. run_on_gpu.sh shows how it was run.

The letters a person may use come from their own PUMS record, so a retiree cannot
be placed at work and a child cannot be given a job.
"""
import hashlib, json, os, sys, time, collections
from pathlib import Path
import numpy as np
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]   # schedules/ and src/
import pums, profiles
BLOCKS = 48                                  # 30-minute resolution
DAYS = ["weekday", "weekday_no_school", "saturday", "sunday"]
STATES = ["fine", "mild", "sick", "recovering"]
LETTERS = ["H", "W", "S", "C", "T", "O", "N"]
LIDX = {c: i for i, c in enumerate(LETTERS)}
MINUTES = [m for m in range(30, 1441, 30)]      # 30-minute multiples
SHOP_MAX = 240     # a single shop or errand stretch is at most 4 hours. In the 400-person check every
                   # normal errand was 3 hours or less; the only longer ones (7.5-11 h) were mistakes

SYS = ("Write a person's whole day as an ordered list of stretches, starting at midnight.\n"
       "Each stretch is {\"l\": place, \"m\": minutes}. The minutes MUST add up to 1440 "
       "(24 hours). Stretches follow one another in order, so you only give how long each "
       "one lasts.\n"
       "Places: H=home  W=workplace  S=school  C=shop or errand  "
       "O=with other people away from home (visiting another home, church, a gathering, "
       "a restaurant, group recreation or sport)  N=inside the care facility\n"
       "A walk or exercise on your own or with your household near home counts as H, not O.\n"
       "Example for someone who starts work at 07:00 and works 8 hours:\n"
       '  [{"l":"H","m":420},{"l":"W","m":480},{"l":"C","m":60},{"l":"H","m":480}]\n'
       "RULES\n"
       "- EVERY employed person has a W stretch on a weekday. If the description gives a "
       "required W length in minutes, use that number.\n"
       "- The first stretch is H (asleep at home), unless they work nights.\n"
       "- Make the first H stretch long enough that work begins at their stated arrival time.\n"
       "- A school day is about 7 hours, starting around 08:00.\n"
       "- Give 16 days: weekday, weekday_no_school, saturday, sunday, each as fine, mild, "
       "sick and recovering.\n"
       "    weekday            an ordinary weekday when school meets in person.\n"
       "    weekday_no_school  a weekday when school does NOT meet in person (remote "
       "learning or a school holiday). Work is unaffected.\n"
       "- The four health states MUST differ:\n"
       "    fine       their normal day.\n"
       "    mild       slightly unwell.\n"
       "    sick       feverish and clearly ill.\n"
       "    recovering getting better.\n"
       "  Decide realistically what THIS person would do in each, given their job, "
       "household and circumstances.\n"
       "- Nobody attends school at the weekend.\n"
       "- Weekend work: only people whose description says they work weekends have a W "
       "stretch on Saturday or Sunday.\n"
       "- Church: only people whose description says they attend church go, for about "
       "90 minutes on Sunday morning.\n"
       "- Shops and errands happen during normal opening hours, roughly 08:00 to 21:00.\n"
       "- Keep errands and outings realistic. On a typical day most people spend under an "
       "hour shopping or on errands, and social visits outside the home are short and not "
       "every day. Many days have no outings at all beyond work or school.\n"
       "- Keep it to a handful of stretches per day.")

def schema_for(p, i):
    wk = profiles.alphabet(p, i, weekend=False)
    we = profiles.alphabet(p, i, weekend=True)
    one = lambda letters, mins: {"type": "object", "additionalProperties": False,
                                 "required": ["l", "m"],
                                 "properties": {"l": {"type": "string", "enum": letters},
                                                "m": {"type": "integer", "enum": mins}}}
    def seg(al):
        if "C" not in al: return one(al, MINUTES)
        return {"anyOf": [one([x for x in al if x != "C"], MINUTES),
                          one(["C"], [m for m in MINUTES if m <= SHOP_MAX])]}
    day = lambda al: {"type": "object", "required": STATES, "additionalProperties": False,
                      "properties": {s: {"type": "array", "minItems": 1, "maxItems": 12,
                                         "items": seg(al)} for s in STATES}}
    return {"type": "object", "required": DAYS, "additionalProperties": False,
            "properties": {"weekday": day(wk), "weekday_no_school": day(we),
                           "saturday": day(we), "sunday": day(we)}}

def rasterise(segments, fallback=0):
    """Ordered {place, minutes} stretches -> 48 half-hour blocks.

    Stretches run back to back, so overlaps and zero-length gaps cannot occur.
    Anything left over at the end of the day is spent at home."""
    out = np.full(BLOCKS, fallback, np.int8)
    at = 0
    for sgm in segments:
        try:
            l = LIDX[sgm["l"]]; m = int(sgm["m"])
        except Exception:
            continue
        if m <= 0: continue
        n = m // 30
        if n <= 0: continue
        out[at: min(at + n, BLOCKS)] = l
        at += n
        if at >= BLOCKS: break
    return out

def main(n_people, model, outfile, chunk=10000, situation=""):
    pop = pums.load(target=n_people)
    by = collections.defaultdict(list)
    for i, h in enumerate(pop["hid"]): by[int(h)].append(i)
    outfile = Path(outfile)
    pop_file = outfile.with_suffix(".pop.npz")
    np.savez_compressed(pop_file, **{k: v for k, v in pop.items() if isinstance(v, np.ndarray)},
                        job=np.array([x or "" for x in pop["job"]]),
                        commute=np.array([x or "" for x in pop["commute"]]))
    print(f"saved population -> {pop_file}", flush=True)

    llm = LLM(model=model, max_model_len=5120, gpu_memory_utilization=0.92)
    # the checkpoint is only resumed if the model, every prompt text and the schema are unchanged
    src = b"".join(Path(m.__file__).read_bytes() for m in (pums, profiles))
    tag = hashlib.sha256((model + "\x00" + SYS + "\x00" + situation + f"\x00shopmax{SHOP_MAX}").encode() + src).hexdigest()[:16]
    ck = outfile.with_suffix(".ckpt.npy"); st = outfile.with_suffix(".ckpt.json")
    sched = np.zeros((pop["n"], len(DAYS), 4, BLOCKS), np.int8); done, bad = 0, []
    if ck.exists() and st.exists():
        state = json.load(open(st))
        if state.get("tag") == tag and int(state.get("n", -1)) == pop["n"]:
            sched = np.load(ck); done = int(state["done"]); bad = list(state["bad"])
            print(f"resuming at {done:,}", flush=True)
        else:
            print("checkpoint is from a different prompt - starting fresh", flush=True)

    t0 = time.time()
    for start in range(done, pop["n"], chunk):
        idx = range(start, min(start + chunk, pop["n"]))
        prompts, sps = [], []
        for i in idx:
            ages = [int(pop["age"][i])] + [int(pop["age"][j]) for j in by[int(pop["hid"][i])] if j != i]
            txt = profiles.text(pop, i, ages)
            if situation: txt = txt + "\n\n" + situation
            prompts.append(f"<|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n")
            sps.append(SamplingParams(temperature=0.9, top_p=0.95, max_tokens=3400,
                       structured_outputs=StructuredOutputsParams(json=schema_for(pop, i))))
        out = llm.generate(prompts, sps)
        for i, o in zip(idx, out):
            try:
                d = json.loads(o.outputs[0].text)
                for a, dd in enumerate(DAYS):
                    for b, ss in enumerate(STATES):
                        sched[i, a, b] = rasterise(d[dd][ss])
            except Exception:
                bad.append(i); continue
            # NO post-processing: the schedule is exactly what the model wrote.
        done = min(start + chunk, pop["n"]); el = time.time() - t0
        tmp = str(ck) + ".tmp.npy"; np.save(tmp, sched); os.replace(tmp, ck)
        json.dump({"done": int(done), "bad": bad, "model": model, "tag": tag, "n": int(pop["n"])},
                  open(str(st) + ".tmp", "w")); os.replace(str(st) + ".tmp", st)
        rate = done / max(el, 1e-9)
        print(f"  CKPT {done:,}/{pop['n']:,}  {el/60:.1f} min  eta {(pop['n']-done)/max(rate,1e-9)/3600:.2f} h  bad={len(bad)}", flush=True)
    np.save(outfile, sched)
    json.dump({"n": int(pop["n"]), "bad": bad[:3000], "n_bad": len(bad), "model": model,
               "hours": (time.time()-t0)/3600, "population_file": pop_file.name},
              open(str(outfile) + ".meta.json", "w"))
    print(f"SAVED {outfile}  {pop['n']:,} people  bad={len(bad)}  {(time.time()-t0)/3600:.2f} h")

if __name__ == "__main__":
    n = int(sys.argv[1]); model = sys.argv[2]; outfile = sys.argv[3]
    sit = open(sys.argv[4]).read().strip() if len(sys.argv) > 4 else ""
    if sit: print(f"situation ({len(sit)} chars) loaded", flush=True)
    main(n, model, outfile, situation=sit)
