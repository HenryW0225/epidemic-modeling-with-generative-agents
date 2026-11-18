"""Generate each person's days with a local LLM.

Per person, 14 days: an ordinary week when they are well (Monday to Sunday), a student's weekday without school, and a
weekday and a weekend day when mildly unwell, sick and recovering. A whole week, not one typical weekday, because a
typical day cannot show how often people do things: a twice-weekly shop becomes a daily one, and a weekly evening with
friends disappears. Each day is an ordered list of stretches, each a place and the clock time it ends; we turn them into
48 half-hour blocks. run_on_gpu.sh shows how it was run.

The letters a person may use come from their own PUMS record, so a retiree cannot be placed at work and a child cannot
be given a job.
"""
import hashlib, json, os, sys, time, collections
from pathlib import Path
import numpy as np
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]   # schedules/ and src/
import county, pums, profiles
BLOCKS = 48                                  # 30-minute resolution
WEEK = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
DAYS = WEEK + ["weekday_no_school", "weekday_mild", "weekend_mild", "weekday_sick", "weekend_sick",
               "weekday_recovering", "weekend_recovering"]       # the 14 days of a schedule file, in this order (sim.py)
LETTERS = ["H", "W", "S", "C", "T", "O", "N", "R"]      # R: working from home (home, in the simulation)
LIDX = {c: i for i, c in enumerate(LETTERS)}
TIMES = [f"{m // 60:02d}:{m % 60:02d}" for m in range(30, 1441, 30)]   # "00:30" ... "24:00", the end of a stretch

SYS = ("Write a person's days. Each day is an ordered list of stretches starting at midnight; each stretch is "
       "{\"l\": place, \"until\": \"HH:MM\"}: where they are, and the time that stretch ends. Times are in half hours, "
       "each later than the one before, and the last stretch of every day ends at \"24:00\".\n"
       "Places: H=home  W=workplace  R=working from home  S=school  C=shop or errand  "
       "O=with other people away from home (visiting another home, church, a gathering, "
       "a restaurant or bar, a club, group recreation or sport)  N=inside the care facility\n"
       "A walk or exercise on your own or with your household near home counts as H, not O.\n"
       "Example of a day for someone who works from 07:00 to 15:00:\n"
       '  [{"l":"H","until":"07:00"},{"l":"W","until":"15:00"},{"l":"H","until":"24:00"}]\n'
       "THE DAYS\n"
       "    monday ... sunday   an ordinary week when they are well. Their days can differ from one another, the way "
       "this person's days really differ.\n"
       "    weekday_no_school   (students only) a weekday when school does not meet in person: remote learning or a "
       "school holiday. Work is unaffected.\n"
       "    weekday_mild, weekend_mild               slightly unwell, on a weekday and at the weekend.\n"
       "    weekday_sick, weekend_sick               feverish and clearly ill.\n"
       "    weekday_recovering, weekend_recovering   getting better.\n"
       "  Decide realistically what THIS person would do on each day, given their job, household and circumstances.\n"
       "RULES\n"
       "- EVERY employed person works on their working days, at the times the description gives: a W stretch at the "
       "workplace, or an R stretch on days they work from home.\n"
       "- The first stretch is H (asleep at home), unless they work nights.\n"
       "- School meets Monday to Friday, about 7 hours from around 08:00. Nobody attends school at the weekend.\n"
       "- Weekend work: only people whose description says they work weekends work on Saturday or Sunday.\n"
       "- Church: only people whose description says they attend church go, for about 90 minutes on Sunday morning, "
       "starting between 08:00 and 10:30.\n"
       "- Shops and errands happen during normal opening hours, roughly 08:00 to 21:00; one shop or errand stretch "
       "lasts at most 4 hours.\n"
       "- Make each day realistic for THIS person in this situation: whether they go out at all, where, with whom, "
       "for how long and at what time of day.")

def schema_for(p, i):
    """The answer's form for person i: the days they need (a weekday without school only for students), each a list of
    stretches with the places they may use (no school at the weekend or on the weekday without school)."""
    wk, we = profiles.alphabet(p, i, weekend=False), profiles.alphabet(p, i, weekend=True)
    stretch = lambda al: {"type": "object", "additionalProperties": False, "required": ["l", "until"],
                          "properties": {"l": {"type": "string", "enum": al}, "until": {"type": "string", "enum": TIMES}}}
    no_school = lambda d: d in ("saturday", "sunday", "weekday_no_school") or d.startswith("weekend")
    days = [d for d in DAYS if d != "weekday_no_school" or p["student"][i]]
    return {"type": "object", "required": days, "additionalProperties": False,
            "properties": {d: {"type": "array", "minItems": 1, "maxItems": 14, "items": stretch(we if no_school(d) else wk)}
                           for d in days}}

def rasterise(stretches):
    """Ordered {place, until} stretches -> 48 half-hour blocks. A day whose times do not rise cannot be read (ValueError:
    the person is re-sampled); anything after the last stretch, if it ends before midnight, is spent at home."""
    out = np.zeros(BLOCKS, np.int8); at = 0
    for s in stretches:
        end = TIMES.index(s["until"]) + 1
        if end <= at: raise ValueError("stretch times do not rise")
        out[at:end] = LIDX[s["l"]]; at = end
    return out

def parse(text, student):
    """One answer -> (14 days, 48 blocks). A non-student has no weekday without school (left at home; never used)."""
    d = json.loads(text); rows = np.zeros((len(DAYS), BLOCKS), np.int8)
    for k, name in enumerate(DAYS):
        if name != "weekday_no_school" or student: rows[k] = rasterise(d[name])
    return rows

def load_llm(model):
    """The model on TP GPUs (models over 24 GB need 2), and its own chat format with thinking off for models that have
    it. Used by generate.py and retry_bad.py alike."""
    tp = int(os.environ.get("TP", "1"))
    from transformers import AutoConfig
    mm = "ConditionalGeneration" in (AutoConfig.from_pretrained(model).architectures or [""])[0]   # image-capable model
    # settings for the box: GPU_MEM (share of GPU memory vLLM may use), MAX_BATCHED (tokens per step; fewer leaves more
    # room for answers in progress), MAX_SEQS (answers written at once); they change speed, not what the model writes
    kw = dict(gpu_memory_utilization=float(os.environ.get("GPU_MEM", "0.92")))
    if os.environ.get("MAX_BATCHED"): kw["max_num_batched_tokens"] = int(os.environ["MAX_BATCHED"])
    if os.environ.get("MAX_SEQS"): kw["max_num_seqs"] = int(os.environ["MAX_SEQS"])      # answers written at once
    llm = LLM(model=model, max_model_len=5120, tensor_parallel_size=tp, **kw,
              **({"limit_mm_per_prompt": {"image": 0, "video": 0}} if mm else {}))           # text only
    tok = llm.get_tokenizer()
    def chat(system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return llm, chat, tp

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

    llm, chat, tp = load_llm(model)
    # the checkpoint is only resumed if the model, every prompt text and the schema are unchanged
    src = b"".join(Path(m.__file__).read_bytes() for m in (pums, profiles))
    tag = hashlib.sha256((model + "\x00" + SYS + "\x00" + situation).encode() + src).hexdigest()[:16]
    ck = outfile.with_suffix(".ckpt.npy"); st = outfile.with_suffix(".ckpt.json")
    sched = np.zeros((pop["n"], len(DAYS), BLOCKS), np.int8); done, bad = 0, []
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
            prompts.append(chat(SYS, txt))
            sps.append(SamplingParams(temperature=0.9, top_p=0.95, max_tokens=3400,
                       structured_outputs=StructuredOutputsParams(json=schema_for(pop, i))))
        out = llm.generate(prompts, sps)
        for i, o in zip(idx, out):
            try:
                sched[i] = parse(o.outputs[0].text, bool(pop["student"][i]))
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
    import vllm, huggingface_hub
    rev = huggingface_hub.snapshot_download(model, local_files_only=True).rstrip("/").split("/")[-1]
    json.dump({"n": int(pop["n"]), "bad": bad[:3000], "n_bad": len(bad), "model": model, "model_revision": rev,
               "vllm": vllm.__version__, "gpus": tp, "gpu_mem": os.environ.get("GPU_MEM", "0.92"),
               "max_batched": os.environ.get("MAX_BATCHED", "default"), "max_seqs": os.environ.get("MAX_SEQS", "default"),
               "hours": (time.time()-t0)/3600,
               "population_file": pop_file.name},
              open(str(outfile) + ".meta.json", "w"))
    print(f"SAVED {outfile}  {pop['n']:,} people  bad={len(bad)}  {(time.time()-t0)/3600:.2f} h")

if __name__ == "__main__":
    n = int(sys.argv[1]); model = sys.argv[2]; outfile = sys.argv[3]
    # a file inside counties/ must belong to this run's county (COUNTY): its schedules, and its situation text
    for f in sys.argv[3:5]:
        parts = Path(f).resolve().parts
        if "counties" in parts and parts[parts.index("counties") + 1] != county.NAME:
            raise SystemExit(f"{f} is not in counties/{county.NAME}/ - refusing to write one county's schedules as another's")
    sit = open(sys.argv[4]).read().strip() if len(sys.argv) > 4 else ""
    if sit: print(f"situation ({len(sit)} chars) loaded", flush=True)
    main(n, model, outfile, situation=sit)
