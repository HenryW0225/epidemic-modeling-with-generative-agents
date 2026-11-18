"""Every number the experiment report quotes, read from the result files (nothing typed by hand).

    python3 report/facts.py      -> report/facts.json   (then: node report/build_report.js)
"""
import csv, json, os, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("FACTS_ROOT") or Path(__file__).resolve().parent.parent)   # FACTS_ROOT: a copy, for testing
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "schedules")]
COUNTIES = ("Sanilac", "Huron")
GROUPS = {"home": ["home", "care home"], "gatherings": ["gathering", "church"], "shops": ["shop"],
          "work, school, other": ["work", "healthcare", "school", "car"]}       # as Figure 2

def modules(name):
    """The project's modules for one county (county.py reads COUNTY when it is loaded, and so do the modules using it)."""
    import importlib
    os.environ["COUNTY"] = name.lower()
    import county, pums, locations, profiles, gate, compare_atus
    for m in (county, pums, locations, profiles, gate, compare_atus): importlib.reload(m)
    return county, pums, locations, profiles, gate, compare_atus

def rmse(w, T, a, b): return float(np.sqrt(np.mean((w[a:b] - T[a:b]) ** 2)))
def results(name): return ROOT / "counties" / name.lower() / "results"

def parse_start(t):
    agent, seir, part = [], [], "agent"
    for line in t.splitlines():
        if line.startswith("SEIR"): part = "seir"; continue
        m = re.match(r"^(\S.*?)\s{2,}(\d+)\s+([\d.]+)\s+(\d+)\s+(\d+)(?:\s+(\d+)\s+([-+][\d.]+)%\s+(\d+))?$", line)
        if not m: continue
        g = m.groups(); row = dict(name=g[0], start=int(g[1]), rate=float(g[2]), fit=int(g[3]), forecast=int(g[4]))
        if part == "agent": row.update(order=int(g[5]), effect=float(g[6]), runs=int(g[7])); agent.append(row)
        else: seir.append(row)
    return dict(agent=agent, seir=seir)

def parse_seir_params(t):
    one = re.search(r"one number fitted .*?: fit ([\d.]+), forecast (\d+)", t)
    four = re.search(r"all four fitted: fit ([\d.]+) \((\d+)% better\), latent ([\d.]+) d, infectious ([\d.]+) d, "
                     r"start ([\d.]+), R0 ([\d.]+), forecast (\d+)", t)
    return dict(one_fit=float(one[1]), one_forecast=int(one[2]), four_fit=float(four[1]), better=int(four[2]),
                latent=float(four[3]), infectious=float(four[4]), start=float(four[5]), R0=float(four[6]),
                four_forecast=int(four[7]), at_edge="edge" in t)

def parse_place_split(t):
    lines = t.splitlines(); K = [float(x) for x in lines[1].split()]
    grid = [[int(x) for x in l.split()[1:]] for l in lines[2:2 + len(K)]]
    near = [dict(home=float(m[1]), other=float(m[2]), fit=int(m[3]), forecast=int(m[4]))
            for m in re.finditer(r"homes x([\d.]+), everywhere else x([\d.]+): fit (\d+), forecast with the Nov 18 schedules (\d+)", t)]
    return dict(K=K, grid=grid, best=int(re.search(r"best fit (\d+)", t)[1]), near=near)

def parse_sar(t):
    return [dict(place=m[1], measured=float(m[2]), lo=float(m[3]), hi=float(m[4]), fitted=float(m[6]), verdict=m[7])
            for m in re.finditer(r"^(\w[\w ]*?)\s+([\d.]+)% \(([\d.]+)%-([\d.]+)%\)\s+([\d.]+)%\s+([\d.]+)%\s+(\w+)$", t, re.M)]

def parse_fit_scale(t):
    out = {}
    for m in re.finditer(r"^(least squares|log scale)\s+(SEIR told the order|SEIR|agent model)\s+([\d.]+)\s+(\d+)\s+(\d+)"
                         r"(?:\s+(\d+)\s+([-+][\d.]+)%\s+(\d+))?\s*$", t, re.M):
        crit, model, fitted, fit, fc, fc_pol, eff, runs = m.groups()
        row = dict(fitted=float(fitted), fit=int(fit), forecast=int(fc))
        if fc_pol: row.update(order=int(fc_pol), effect=float(eff))
        out.setdefault(crit, {})[model] = row
    return out

def parse_who(t):
    part = t[t.index("2. WHO GETS INFECTED"):t.index("3. TIME, CROWDING")]
    return {m[1]: dict(people=int(m[2].replace(",", "")), no_change=float(m[3]), order=float(m[4]), where=m[5])
            for m in re.finditer(r"^ {3}(\S.*?)\s+([\d,]+)\s+([\d.]+)%\s+([\d.]+)%(?: +(.*))?$", part, re.M)}

def out_with_others(name):
    """Hours a day out with others in the fall schedules, group-home residents against the other adults: the healthy
    week, Monday to Sunday, as diagnose.py counts hours."""
    s = np.load(ROOT / "counties" / name.lower() / "schedules" / "sched_base.npy", mmap_mode="r")
    p = np.load(ROOT / "counties" / name.lower() / "schedules" / "sched_base.pop.npz", allow_pickle=True)
    O = 5                                                                         # sim.O
    def hours(m): return float(((np.asarray(s[m, :7]) == O).sum((1, 2)) * 0.5 / 7).mean())     # healthy Monday to Sunday
    return dict(group_home=round(hours(p["lives"] == "dorm"), 2), other_adults=round(hours((p["lives"] == "home") & (p["age"] >= 18)), 2),
                group_home_median_age=int(np.median(p["age"][p["lives"] == "dorm"])))

def schedules(name):
    """Each schedule set (the .meta.json files): the LLM's hours, the unreadable answers re-sampled and the most tries one
    needed, any still unreadable; and the gate's measures (gate.py) on the full set."""
    _, _, _, _, gate, _ = modules(name)
    S = ROOT / "counties" / name.lower() / "schedules"; pop = dict(np.load(S / "sched_base.pop.npz", allow_pickle=True))
    out = {}
    for v in ("base", "pol"):
        m = json.loads((S / f"sched_{v}.npy.meta.json").read_text()); tries = [int(x) for x in m.get("resampled", {}).values()]
        ok = np.ones(len(pop["age"]), bool); ok[np.array(m["bad"], dtype=int)] = False
        out[v] = dict(hours=round(float(m["hours"]), 1), resampled=len(tries), most_tries=max(tries, default=0),
                      unparsed=int(m["n_bad"]), model=m["model"], revision=m.get("model_revision"), vllm=m.get("vllm"),
                      gate={k: round(float(x), 6) for k, x in gate.measures(np.load(S / f"sched_{v}.npy"), pop, ok).items()})
    return out

def people(name):
    """The model's residents against the county's 2020 Census profile (the targets of pums.census_weights), the traits
    added to their records, and the places locations.assign builds for them (seed 1, as in every experiment)."""
    county, pums, L, _, _, _ = modules(name)
    p = dict(np.load(county.POP_FILE, allow_pickle=True)); age, lives = p["age"], p["lives"]
    home, inst, dorm = lives == "home", lives == "institution", lives == "dorm"
    _, inv, size = np.unique(p["hid"][home], return_inverse=True, return_counts=True)
    kids, old = np.bincount(inv, weights=age[home] < 18) > 0, np.bincount(inv, weights=age[home] >= 65) > 0
    model = dict(households=int(len(size)), under18=float((age < 18).mean()), age65=float((age >= 65).mean()),
                 with_children=float(kids.mean()), alone65=float(((size == 1) & old).mean()))
    loc = L.assign(p, np.random.default_rng(1)); pt = loc["place_type"]
    grade = np.asarray(p["grade"]).astype(int) - 2; grade = np.where(grade < -1, np.clip(age - 5, -1, 12), grade)  # as assign
    pupil = p["student"] & ~inst; coll = pupil & (grade > 12)
    worker = p["employed"] & home; caution = p["caution"][home | dorm]; college = p["college_mode"][p["college_mode"] >= 0]
    return dict(model={k: round(v, 6) for k, v in model.items()}, census=county.CENSUS, median_age=float(np.median(age)),
                vote=county.VOTE, caution_mix=[round(float(x), 6) for x in pums.caution_mix()],
                caution_drawn=[round(float(x), 6) for x in np.bincount(caution, minlength=5) / len(caution)],
                caution_words=list(pums.CAUTION), caution_answer=list(pums.CAUTION_ANSWER),
                church=round(float(p["church"][home].mean()), 6), weekend_work=round(float(p["weekend_work"][worker].mean()), 6),
                no_car=round(float(p["no_car"][home].mean()), 6), errands=round(float(p["errands_difficulty"][home & (age >= 15)].mean()), 6),
                college_mode=[round(float(x), 6) for x in np.bincount(college, minlength=3) / max(len(college), 1)],
                care_home=int((inst & (age >= 65)).sum()), care_buildings=int(len(np.unique(loc["home"][inst & (age >= 65)]))),
                other_institution=int((inst & (age < 65)).sum()), group_home=int(dorm.sum()),
                nursing_staff=int(loc["care_staff"].sum()), employers=int(L.LOC["workplace_total_est"]),
                employees=int(L.LOC["workplace_total_emp"]), work_teams=int((pt == L.WORK).sum()),
                health_teams=int((pt == L.HEALTH).sum()), shops=int(L.LOC["shop_establishments"]),
                schools=len(L.LOC["schools"]), enrolment=int(sum(s["enrollment"] for s in L.LOC["schools"])),
                pupils=int((pupil & (grade <= 12)).sum()), college=int(coll.sum()), classrooms=int((pt == L.SCHOOL).sum()),
                college_classes=int(len(np.unique(loc["school"][coll]))), workers=int(p["employed"].sum()),
                works_from_home=int(loc["wfh"].sum()))

def spread(name):
    """How the fall schedules differ between people: adults at home (18+) by the days of their healthy week with time
    out with others, overall and by their household's caution; college students' hours at school on a healthy weekday,
    by how they take their classes."""
    S = ROOT / "counties" / name.lower() / "schedules"
    s = np.load(S / "sched_base.npy", mmap_mode="r"); p = np.load(S / "sched_base.pop.npz", allow_pickle=True)
    O, SC = 5, 2                                                                  # generate.LETTERS
    adult = (p["lives"] == "home") & (p["age"] >= 18)
    days = (np.asarray(s[adult, :7]) == O).any(2).sum(1)
    caution = p["caution"][adult]
    coll = (p["lives"] == "home") & (p["college_mode"] >= 0)
    hrs = (np.asarray(s[coll, :5]) == SC).sum(2).mean(1) * 0.5
    return dict(no_outing=round(float((days == 0).mean()), 6), days_out=round(float(days.mean()), 2),
                days_by_caution=[round(float(days[caution == k].mean()), 2) for k in range(5)],
                none_by_caution=[round(float((days[caution == k] == 0).mean()), 6) for k in range(5)],
                college_hours=[round(float(hrs[p["college_mode"][coll] == k].mean()), 2) for k in range(3)])

NO_FACTS = "counties/sanilac/schedules/gate/test_week_qwen3.8-27b.npy"   # 2026-11-11 test: a week per person, rules only

def diaries(A=None):
    """The fall schedules of both counties against the fall 2020 time-use diaries (compare_atus.summary); and the
    November 11 test on the gate's 1,000 Sanilac people whose prompt had no facts from the diaries (the reason the
    final prompt has them)."""
    out = {}
    for name in COUNTIES:
        county, _, _, _, _, ca = modules(name)
        s, A, _ = ca.summary(county.SCHED_BASE, A)
        s["marks"] = [dict(name=a, ok=bool(b), value=c) for a, b, c in s["marks"]]
        out[name] = s
    _, _, _, _, _, ca = modules("Sanilac")
    s, A, _ = ca.summary(ROOT / NO_FACTS, A)
    out["no_facts"] = {k: s[k] for k in ("weekday", "weekend", "church", "work_at_home")}
    out["no_facts"]["marks_passed"] = sum(bool(m[1]) for m in s["marks"]); out["no_facts"]["marks"] = len(s["marks"])
    return out

def county(name):
    d = results(name); r = np.load(d / "run_experiment.npz"); x = np.load(d / "xgb.npz"); dg = np.load(d / "diagnose.npz")
    T, F, NW = r["target"], int(r["fit_weeks"]), len(r["target"])
    pop = int(np.load(ROOT / "counties" / name.lower() / "schedules" / "sched_base.pop.npz", allow_pickle=True)["age"].size)
    models = dict(seir=r["sir"], xgb=x["xgb"], agent=r["base"].mean(0), agent_order=r["pol"].mean(0),
                  seir_order=r["sir_order"], seir_order_lo=r["sir_order_lo"], seir_order_hi=r["sir_order_hi"])
    lo, hi = np.percentile(r["pol"], [2.5, 97.5], 0)
    S = list(dg["settings"]); base_w, pol_w = dg["weekly_by_setting_base"], dg["weekly_by_setting_pol"]
    share = base_w.sum(0) / base_w.sum(); change = pol_w[F:].sum(0) - base_w[F:].sum(0)
    b, p = r["base"][:, F:].sum(1), r["pol"][:, F:].sum(1); on = b > 0
    peak = int(np.argmax(T))
    rng = np.random.default_rng(0); boot = {"agent": [], "agent_order": [], "effect": []}   # the 100 runs resampled, 2,000 times
    for _ in range(2000):
        i = rng.integers(0, len(r["pol"]), len(r["pol"]))
        boot["agent"].append(rmse(r["base"][i].mean(0), T, F, NW)); boot["agent_order"].append(rmse(r["pol"][i].mean(0), T, F, NW))
        boot["effect"].append((p[i].sum() / b[i].sum() - 1) * 100)                   # as run_experiment.py
    return dict(
        population=pop, dates=[str(s) for s in r["dates"]], fit_weeks=F, predicted_weeks=NW - F,
        reported=[int(v) for v in r["reported"]], detection=[round(float(v), 3) for v in r["detection"]],
        real=[round(float(v)) for v in T],
        forecast={k: [None if np.isnan(v) else round(float(v)) for v in w] for k, w in models.items()},
        rmse={k: dict(fit=None if k == "xgb" else round(rmse(w, T, 0, F)), pred=round(rmse(w, T, F, NW)))
              for k, w in models.items()},
        resampled={k: [round(float(v), 1 if k == "effect" else None) for v in np.percentile(x, [2.5, 97.5])] for k, x in boot.items()},
        band=dict(lo=[round(float(v)) for v in lo], hi=[round(float(v)) for v in hi]),
        immune=round(float(r["immune"]) * 100, 2), start=int(r["seeds"]), beta=round(float(r["beta"]), 4),
        R0=round(float(r["beta"]) * float(r["infectious"]), 2), infectious_days=round(float(r["infectious"]), 2),
        kappa=round(float(r["kappa"]), 4), runs=int(r["base"].shape[0]), runs_started=int(r["n_runs"]),
        order_effect=round(float(r["order_effect"]) * 100, 1), runs_lower=round(float(np.mean(p[on] < b[on])) * 100),
        seir_order_effect=round(float(r["seir_order_effect"]) * 100, 1), order_cut=float(r["order_cut"]),
        xgb=dict(depth=int(x["depth"]), trees=int(x["trees"]), counties=int(x["n_counties"]), first_week=str(x["first_week"]),
                 population=next(int(row["pop2020"]) for row in csv.DictReader(open(ROOT / "data" / "mi_county_pop2020.csv")) if row["county"] == name)),
        peak=dict(date=str(r["dates"][peak]), value=round(float(T[peak]))),
        inside_band=int(np.sum((T[F:] >= lo[F:]) & (T[F:] <= hi[F:]))),
        attack=dict(real=round(float(T.sum()) / pop * 100, 1), agent=round(float(r["base"].sum(1).mean()) / pop * 100, 1),
                    agent_order=round(float(r["pol"].sum(1).mean()) / pop * 100, 1)),
        where_share={s: round(float(v) * 100, 1) for s, v in zip(S, share)},
        where_groups={g: dict(share=round(float(sum(share[S.index(m)] for m in ms)) * 100, 1),
                              change=round(float(sum(change[S.index(m)] for m in ms))))
                      for g, ms in GROUPS.items()},
        where_total_change=round(float(change.sum())),
        where_change={s: round(float(v)) for s, v in zip(S, change)},
        hours={str(pl): dict(fall=round(float(a), 2), nov18=round(float(c), 2), change=round((float(c) / float(a) - 1) * 100))
               for pl, a, c in zip(dg["hours_places"], dg["hours_fall"], dg["hours_nov18"])},
        who=parse_who((d / "diagnose.txt").read_text()), out_with_others=out_with_others(name), schedules=schedules(name),
        check_start=parse_start((d / "check_start.txt").read_text()),
        check_seir_params=parse_seir_params((d / "check_seir_params.txt").read_text()),
        check_place_split=parse_place_split((d / "check_place_split.txt").read_text()),
        check_sar=parse_sar((d / "check_sar.txt").read_text()),
        check_fit_scale=parse_fit_scale((d / "check_fit_scale.txt").read_text()))

def run_record():
    t = (ROOT / "results" / "run_all.log").read_text()
    steps = re.findall(r"^\d\d:\d\d (\w+) (\w+) done \((\d+) min\)", t, re.M)
    return dict(started=re.search(r"started (.*)", t)[1], versions=t.splitlines()[2],
                schedules={path: md5 for md5, path in re.findall(r"^\s+([0-9a-f]{32})\s+(counties/\w+/schedules/sched_\w+\.npy)", t, re.M)},
                minutes=sum(int(s[2]) for s in steps), steps=[dict(county=s[0], step=s[1], minutes=int(s[2])) for s in steps])

def prompts():
    import collections, ast
    _, _, _, profiles, _, _ = modules("Sanilac")
    gen = (ROOT / "src" / "schedules" / "generate.py").read_text()
    system = ast.literal_eval(re.search(r"SYS = (\(.*?\))\n\ndef schema_for", gen, re.S).group(1))
    p = dict(np.load(ROOT / "counties" / "sanilac" / "schedules" / "sched_base.pop.npz", allow_pickle=True)); n = len(p["age"])
    hh = collections.defaultdict(list)
    for i, h in enumerate(p["hid"]): hh[int(h)].append(i)
    home = lambda i: p["lives"][i] == "home"
    picks = [next(i for i in range(n) if home(i) and p["employed"][i] and p["essential"][i] and 30 <= p["age"][i] <= 55
                  and p["hours"][i] >= 35 and p["arrive"][i] >= 0 and not p["weekend_work"][i]),
             next(i for i in range(n) if home(i) and p["age"][i] >= 65 and not p["employed"][i]),
             next(i for i in range(n) if home(i) and p["student"][i] and 15 <= p["age"][i] <= 17 and 11 <= p["grade"][i] <= 14)]
    data = ROOT / "counties" / "sanilac" / "data"
    return dict(system=system, fall=(data / "situation_fall2020.txt").read_text().strip(),
                nov18=(data / "situation_nov18.txt").read_text().strip(),
                examples=[profiles.text(p, i, [int(p["age"][i])] + [int(p["age"][j]) for j in hh[int(p["hid"][i])] if j != i])
                          for i in picks])

if __name__ == "__main__":
    facts = {name: dict(county(name), people=people(name), spread=spread(name)) for name in COUNTIES}
    facts["run"] = run_record(); facts["prompts"] = prompts(); facts["diaries"] = diaries()
    out = Path(__file__).resolve().parent / "facts.json"
    out.write_text(json.dumps(facts, indent=1))
    print("->", out)
