"""Generate each person's days with a local LLM.

The prompt has three parts and nothing else:
    general    (SYS, the same for everyone) the answer's form, the places and the days
    situation  how rural Americans spent their days that autumn, from the fall 2020 time-use diaries
               (data/diary_facts_fall2020.txt), and the state's rules in force (counties/<county>/data/situation_*.txt)
    person     their profile (profiles.py): their household, town, work, school and habits, from their census
               record and their real places (places.py), followed by "Write this person's days in this situation."
Per person, 15 days: an ordinary week when they are well (Monday to Sunday), Thanksgiving, a student's weekday
without school, and a weekday and a weekend day when mildly unwell, sick and recovering. A whole week, not one typical
weekday, because a typical day cannot show how often people do things. Each day is an ordered list of stretches, each
a place and the clock time it ends; we turn them into 48 half-hour blocks. run_on_gpu.sh shows how it was run.

The places a person may use come from their own record (profiles.alphabet), so a retiree cannot be placed at work
and a child cannot be given a job. DRAW (1 or 2) picks the sampling seeds: two draws of the same prompts. SHARD k/K
writes every K-th person starting at k, so one set can be written on several GPUs at once (merge_shards.py joins them).
"""
import hashlib, json, os, sys, time, collections
from pathlib import Path
import numpy as np
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]   # schedules/ and src/
import county, pums, profiles, places
BLOCKS = 48                                  # 30-minute resolution
WEEK = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
DAYS = WEEK + ["thanksgiving", "weekday_no_school", "weekday_mild", "weekend_mild", "weekday_sick", "weekend_sick",
               "weekday_recovering", "weekend_recovering"]       # the 15 days of a schedule file, in this order (sim.py)
LETTERS = ["H", "W", "R", "S", "C", "M", "F", "V", "G", "P", "E", "N"]
LIDX = {c: i for i, c in enumerate(LETTERS)}
TIMES = [f"{m // 60:02d}:{m % 60:02d}" for m in range(30, 1441, 30)]   # "00:30" ... "24:00", the end of a stretch
DIARY = county.SHARED / "diary_facts_fall2020.txt"

SYS = ("Write one person's days. Each day is an ordered list of stretches starting at midnight; each stretch is "
       "{\"l\": place, \"until\": \"HH:MM\"}: where they are, and the time that stretch ends. Times are in half hours, "
       "each later than the one before, and the last stretch of every day ends at \"24:00\". Something that goes on past "
       "midnight, such as a night shift, ends at 24:00 and the next day begins with the rest of it.\n"
       "Places:\n"
       "  H  at home (also time outdoors alone or with their own household: a walk, yard work, hunting)\n"
       "  W  at their workplace\n"
       "  R  working from home\n"
       "  S  at school or college, in person\n"
       "  C  a store or an errand (groceries, gas, pharmacy, bank, post office, other shopping, picking up takeout)\n"
       "  M  a doctor, dentist, clinic or hospital, as a patient or visitor\n"
       "  F  eating or drinking at a restaurant, bar or cafe\n"
       "  V  visiting one other household at its home\n"
       "  G  a gathering of several households (a party, a family dinner, a club or group meeting)\n"
       "  P  a church or other religious service\n"
       "  E  exercise, sport or recreation with people outside the household (a gym, a team sport, bowling, a cinema)\n"
       "  N  inside the care facility where they live\n"
       "Example of a day for someone who works from 07:00 to 15:00:\n"
       '  [{"l":"H","until":"07:00"},{"l":"W","until":"15:00"},{"l":"H","until":"24:00"}]\n'
       "The days:\n"
       "  monday ... sunday   a week in this situation, when they are well. Their days can differ from one another, the "
       "way this person's days really differ.\n"
       "  thanksgiving        Thanksgiving Day, Thursday 26 November, in this situation, when they are well.\n"
       "  weekday_no_school   (students only) a weekday when their school does not meet in person: remote learning or a "
       "school holiday. Work is unaffected.\n"
       "  weekday_mild, weekend_mild               slightly unwell, on a weekday and at the weekend.\n"
       "  weekday_sick, weekend_sick               feverish and clearly ill.\n"
       "  weekday_recovering, weekend_recovering   getting better.\n"
       "Write what this person would really do on each day in this situation, given who they are.")

def no_school(d):
    return d in ("saturday", "sunday", "thanksgiving", "weekday_no_school") or d.startswith("weekend")

def schema_for(p, i):
    """The answer's form for person i: the days they need (a weekday without school only for students), each a list of
    stretches with the places they may use (no school at the weekend, on Thanksgiving or on the weekday without
    school)."""
    wk, we = profiles.alphabet(p, i, weekend=False), profiles.alphabet(p, i, weekend=True)
    stretch = lambda al: {"type": "object", "additionalProperties": False, "required": ["l", "until"],
                          "properties": {"l": {"type": "string", "enum": al}, "until": {"type": "string", "enum": TIMES}}}
    days = [d for d in DAYS if d != "weekday_no_school" or p["student"][i]]
    return {"type": "object", "required": days, "additionalProperties": False,
            "properties": {d: {"type": "array", "minItems": 1, "maxItems": 16, "items": stretch(we if no_school(d) else wk)}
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
    """One answer -> (15 days, 48 blocks). A non-student has no weekday without school (left at home; never used)."""
    d = json.loads(text); rows = np.zeros((len(DAYS), BLOCKS), np.int8)
    for k, name in enumerate(DAYS):
        if name != "weekday_no_school" or student: rows[k] = rasterise(d[name])
    return rows

def load_llm(model):
    """The model on TP GPUs, and its own chat format with thinking off for models that have it."""
    tp = int(os.environ.get("TP", "1"))
    from transformers import AutoConfig
    mm = "ConditionalGeneration" in (AutoConfig.from_pretrained(model).architectures or [""])[0]   # image-capable model
    # settings for the box: GPU_MEM (share of GPU memory vLLM may use), MAX_BATCHED (tokens per step), MAX_SEQS
    # (answers written at once); they change speed, not what the model writes
    kw = dict(gpu_memory_utilization=float(os.environ.get("GPU_MEM", "0.92")))
    if os.environ.get("MAX_BATCHED"): kw["max_num_batched_tokens"] = int(os.environ["MAX_BATCHED"])
    if os.environ.get("MAX_SEQS"): kw["max_num_seqs"] = int(os.environ["MAX_SEQS"])
    llm = LLM(model=model, max_model_len=6144, tensor_parallel_size=tp, **kw,
              **({"limit_mm_per_prompt": {"image": 0, "video": 0}} if mm else {}))           # text only
    tok = llm.get_tokenizer()
    def chat(system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return llm, chat, tp

def population():
    """The county's residents (the same people as every earlier set: pums.load is unchanged in what it draws), their
    real places, and each one's household members."""
    pop = pums.load(target=county.POP)
    P = places.load(); world = places.assign(pop, P)
    by = collections.defaultdict(list)
    for i, h in enumerate(pop["hid"]):
        if pop["lives"][i] == "home": by[int(h)].append(i)
    return pop, P, world, by

def prompt_text(pop, P, world, by, i, situation):
    """The situation (diary facts and the rules in force, the same for everyone in a set, so the model reads it once
    for all), then the person's profile, then the request: the same for every set."""
    members = [j for j in by.get(int(pop["hid"][i]), []) if j != i] if pop["lives"][i] == "home" else []
    return (situation + "\n\nThe person:\n" + profiles.text(pop, i, members, P, world)
            + "\n\nWrite this person's days in this situation.")

def sampling(pop, i, draw):
    """Sampling settings for person i in a draw: the same settings as every earlier set, and a seed of its own so a
    draw can be repeated."""
    seed = int(hashlib.sha256(f"{county.NAME}:{draw}:{i}".encode()).hexdigest()[:8], 16)
    return SamplingParams(temperature=0.9, top_p=0.95, max_tokens=3000, seed=seed,
                          structured_outputs=StructuredOutputsParams(json=schema_for(pop, i)))

def main(model, outfile, situation, draw, shard=(0, 1), chunk=4000, limit=None, tries=30):
    """Write the schedules of shard k of K (people i with i % K == k) of the county's first `limit` residents (all by
    default). A set written on several GPUs at once is one shard per GPU, joined by merge_shards.py. Anyone whose answer
    cannot be read is asked again with the same prompt and a seed moved on by the try, up to `tries` times."""
    pop, P, world, by = population()
    n = pop["n"] if limit is None else min(limit, pop["n"])
    k, K = shard; mine = list(range(k, n, K))
    outfile = Path(outfile)
    pop_file = outfile.with_suffix(".pop.npz")
    np.savez_compressed(pop_file, **{x: v for x, v in pop.items() if isinstance(v, np.ndarray)},
                        job=np.array([x or "" for x in pop["job"]]), commute=np.array([x or "" for x in pop["commute"]]),
                        **{"place_" + x: v for x, v in world.items()})
    print(f"saved population and places -> {pop_file}", flush=True)

    llm, chat, tp = load_llm(model)
    # the checkpoint is only resumed if the model, every prompt text, the draw, the shard and the code that writes them
    # are unchanged
    src = b"".join(Path(m.__file__).read_bytes() for m in (pums, profiles, places)) + (county.DATA / "places.json").read_bytes() \
          + Path(__file__).read_bytes()
    tag = hashlib.sha256((model + "\x00" + SYS + "\x00" + situation + f"\x00{draw}").encode() + src).hexdigest()[:16]
    ck = outfile.with_suffix(".ckpt.npy"); st = outfile.with_suffix(".ckpt.json")
    sched = np.zeros((n, len(DAYS), BLOCKS), np.int8); done, bad = 0, []
    if ck.exists() and st.exists():
        state = json.load(open(st))
        if state.get("tag") == tag and int(state.get("n", -1)) == n and state.get("shard") == [k, K]:
            sched = np.load(ck); done = int(state["done"]); bad = list(state["bad"])
            print(f"resuming at {done:,} of {len(mine):,}", flush=True)
        else:
            print("checkpoint is from a different prompt - starting fresh", flush=True)

    def ask(people, t=0):
        """Answers for these people; t > 0 moves each one's seed on for a retry."""
        sps = []
        for i in people:
            sp = sampling(pop, i, draw)
            if t: sp.seed = (sp.seed + 7919 * t) % (2 ** 31)
            sps.append(sp)
        return llm.generate([chat(SYS, prompt_text(pop, P, world, by, i, situation)) for i in people], sps)

    t0 = time.time()
    for start in range(done, len(mine), chunk):
        idx = mine[start:start + chunk]
        for i, o in zip(idx, ask(idx)):
            try:
                sched[i] = parse(o.outputs[0].text, bool(pop["student"][i]))
            except Exception:
                bad.append(i)
            # NO post-processing: the schedule is exactly what the model wrote.
        done = min(start + chunk, len(mine)); el = time.time() - t0
        tmp = str(ck) + ".tmp.npy"; np.save(tmp, sched); os.replace(tmp, ck)
        json.dump({"done": int(done), "bad": bad, "model": model, "tag": tag, "n": int(n), "shard": [k, K]},
                  open(str(st) + ".tmp", "w")); os.replace(str(st) + ".tmp", st)
        print(f"  CKPT {done:,}/{len(mine):,}  {el/60:.1f} min  bad={len(bad)}", flush=True)
    first_bad, resampled = list(bad), {}
    for t in range(1, tries + 1):                     # the few answers that could not be read, asked again
        if not bad: break
        left = []
        for i, o in zip(bad, ask(bad, t)):
            try:
                sched[i] = parse(o.outputs[0].text, bool(pop["student"][i])); resampled[str(i)] = t
            except Exception:
                left.append(i)
        bad = left
    np.save(outfile, sched)
    import vllm, huggingface_hub, socket, torch
    rev = huggingface_hub.snapshot_download(model, local_files_only=True).rstrip("/").split("/")[-1]
    json.dump({"n": int(n), "shard": [k, K], "bad": bad, "n_bad": len(bad), "first_unparsed": len(first_bad),
               "resampled": resampled, "model": model, "model_revision": rev, "draw": draw, "vllm": vllm.__version__,
               "letters": LETTERS, "days": DAYS,
               "gpus": tp, "gpu": torch.cuda.get_device_name(0), "host": socket.gethostname(),
               "gpu_mem": os.environ.get("GPU_MEM", "0.92"), "max_seqs": os.environ.get("MAX_SEQS", "default"),
               "hours": (time.time()-t0)/3600, "population_file": pop_file.name, "tag": tag},
              open(str(outfile) + ".meta.json", "w"))
    print(f"SAVED {outfile}  shard {k}/{K}: {len(mine):,} people, {len(first_bad)} re-asked, {len(bad)} still unreadable, "
          f"{(time.time()-t0)/3600:.2f} h")

def situation_text(path):
    """The shared diary facts, then the situation file of this county (the rules in force)."""
    return DIARY.read_text().strip() + "\n\n" + open(path).read().strip()

if __name__ == "__main__":
    # generate.py MODEL OUTFILE SITUATION_FILE [LIMIT]; from the environment DRAW (default 1) and SHARD "k/K" (default 0/1)
    model, outfile, sit_file = sys.argv[1], sys.argv[2], sys.argv[3]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    for f in (outfile, sit_file):            # a file inside counties/ must belong to this run's county (COUNTY)
        parts = Path(f).resolve().parts
        if "counties" in parts and parts[parts.index("counties") + 1] != county.NAME:
            raise SystemExit(f"{f} is not in counties/{county.NAME}/ - refusing to write one county's schedules as another's")
    sit = situation_text(sit_file); draw = int(os.environ.get("DRAW", "1"))
    shard = tuple(int(x) for x in os.environ.get("SHARD", "0/1").split("/"))
    print(f"situation ({len(sit)} chars) loaded, draw {draw}, shard {shard[0]}/{shard[1]}", flush=True)
    main(model, outfile, sit, draw, shard=shard, limit=limit)
