"""Every number the experiment report quotes, read from the result files (nothing typed by hand).

    python3 report/facts.py      -> report/facts.json   (then: node report/build_report.js)
"""
import csv, json, os, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("FACTS_ROOT") or Path(__file__).resolve().parent.parent)   # FACTS_ROOT: a copy, for testing
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "schedules")]
COUNTIES = ("Sanilac", "Huron")
GROUPS = {"home and care homes": ["home", "care home"], "visits and gatherings": ["gathering"], "eating out": ["restaurant"],
          "stores, church, recreation": ["store", "church", "recreation"],
          "work, school, health care, car": ["work", "healthcare", "school", "car"]}       # as Figure 3 (figures.py)
OUT_WITH_OTHERS = (6, 7, 8, 9, 10)          # generate.LETTERS: F V G P E (eating out, visits, gatherings, church, recreation)
SCHOOL = 3

def modules(name):
    """The project's modules for one county (county.py reads COUNTY when it is loaded, and so do the modules using it)."""
    import importlib
    os.environ["COUNTY"] = name.lower()
    import county, pums, locations, places, profiles, gate, compare_atus
    for m in (county, pums, locations, places, profiles, gate, compare_atus): importlib.reload(m)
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

def window(name, run_file, xgb_file):
    """Another test or model, each model's errors: run_file (agent model and SEIR) with xgb_file; None if not run."""
    d = results(name); f, g = d / run_file, d / xgb_file
    if not (f.exists() and g.exists()): return None
    r, x = np.load(f), np.load(g); T, F, NW = r["target"], int(r["fit_weeks"]), len(r["target"])
    models = dict(agent_order=r["pol"].mean(0), agent=r["base"].mean(0), seir=r["sir"], xgb=x["xgb"], seir_order=r["sir_order"])
    if "sir_outside" in r.files: models.update(seir_outside=r["sir_outside"], seir_outside_order=r["sir_outside_order"])
    return dict(fit_weeks=F, predicted_weeks=NW - F, kappa=round(float(r["kappa"]), 4), order_effect=round(float(r["order_effect"]) * 100, 1),
                forecast={k: [None if np.isnan(v) else round(float(v)) for v in w] for k, w in models.items()},
                rmse={k: dict(fit=None if k == "xgb" else round(rmse(w, T, 0, F)), pred=round(rmse(w, T, F, NW))) for k, w in models.items()})

def parse_who(t):
    part = t[t.index("2. WHO GETS INFECTED"):t.index("3. TIME, CROWDING")]
    return {m[1]: dict(people=int(m[2].replace(",", "")), no_change=float(m[3]), order=float(m[4]), where=m[5])
            for m in re.finditer(r"^ {3}(\S.*?)\s+([\d,]+)\s+([\d.]+)%\s+([\d.]+)%(?: +(.*))?$", part, re.M)}

def out_with_others(name):
    """Hours a day out with others in the fall schedules, group-home residents against the other adults: the healthy
    week, Monday to Sunday, as diagnose.py counts hours."""
    s = np.load(ROOT / "counties" / name.lower() / "schedules" / "sched_base.npy", mmap_mode="r")
    p = np.load(ROOT / "counties" / name.lower() / "schedules" / "sched_base.pop.npz", allow_pickle=True)
    def hours(m): return float((np.isin(np.asarray(s[m, :7]), OUT_WITH_OTHERS).sum((1, 2)) * 0.5 / 7).mean())
    return dict(group_home=round(hours(p["lives"] == "dorm"), 2), other_adults=round(hours((p["lives"] == "home") & (p["age"] >= 18)), 2),
                group_home_median_age=int(np.median(p["age"][p["lives"] == "dorm"])))

def schedules(name):
    """Each schedule set (the .meta.json files): the LLM's hours, the unreadable answers re-sampled and the most tries one
    needed, any still unreadable; and the gate's measures (gate.py) on the full set."""
    _, _, _, _, gate, _ = modules(name)
    S = ROOT / "counties" / name.lower() / "schedules"; pop = dict(np.load(S / "sched_base.pop.npz", allow_pickle=True))
    out = {}
    for v in ("base", "pol", "base_d2", "pol_d2"):
        if not (S / f"sched_{v}.npy.meta.json").exists(): continue
        m = json.loads((S / f"sched_{v}.npy.meta.json").read_text()); tries = [int(x) for x in m.get("resampled", {}).values()]
        ok = np.ones(len(pop["age"]), bool); ok[np.array(m["bad"], dtype=int)] = False
        out[v] = dict(hours=round(sum(float(x["hours"]) for x in m.get("shards", [])), 1), resampled=len(tries),
                      most_tries=max(tries, default=0), unparsed=int(m["n_bad"]), model=m["model"],
                      revision=m.get("model_revision"), vllm=m.get("vllm"),
                      gate={k: round(float(x), 6) for k, x in gate.measures(np.load(S / f"sched_{v}.npy"), pop, ok).items()}
                            if (S / f"sched_{v}.npy").exists() else None)          # None: the set itself not copied here
    return out

def world_of(p):
    """The fixed places saved with the population (schedules/places.py), as places.assign returns them."""
    return {k[len("place_"):]: p[k] for k in p if k.startswith("place_")}

def people(name):
    """The model's residents against the county's 2020 Census profile (the targets of pums.census_weights), the traits
    added to their records, their fixed real places, and the places of one run (locations.assign, seed 0, as
    calibrate_risk.py uses)."""
    county, pums, L, _, _, _ = modules(name)
    import places as PL
    p = dict(np.load(county.POP_FILE, allow_pickle=True)); age, lives = p["age"], p["lives"]
    home, inst, dorm = lives == "home", lives == "institution", lives == "dorm"
    _, inv, size = np.unique(p["hid"][home], return_inverse=True, return_counts=True)
    kids, old = np.bincount(inv, weights=age[home] < 18) > 0, np.bincount(inv, weights=age[home] >= 65) > 0
    model = dict(households=int(len(size)), under18=float((age < 18).mean()), age65=float((age >= 65).mean()),
                 with_children=float(kids.mean()), alone65=float(((size == 1) & old).mean()))
    P = PL.load(); w = world_of(p); fips = P["fips"]
    loc = L.assign(p, np.random.default_rng(0), P); pt = loc["place_type"]
    worker = p["employed"] & home; caution = p["caution"][home | dorm]; college = p["college_mode"][p["college_mode"] >= 0]
    wb = w["work_block"]; wfh = p["employed"] & (p["commute"] == "works from home")
    at_home = p["employed"] & w["self_employed"] & ~wfh & (wb == w["home_block"])     # as locations.py and profiles.py
    goes = p["employed"] & ~wfh & ~at_home & (wb != "")
    outside = goes & np.array([not x.startswith(fips) for x in wb])
    grade = np.asarray(p["grade"]).astype(int)
    pupil = p["student"] & ~inst & (grade <= 14); coll = p["student"] & ~inst & (grade >= 15)
    v = loc["venues"]; g = loc["group_hh"]
    group_people = [int(sum(np.bincount(loc["hh"])[h] for h in row if h >= 0)) for row in g]
    return dict(model={k: round(x, 6) for k, x in model.items()}, census=county.CENSUS, median_age=float(np.median(age)),
                vote=county.VOTE, caution_mix=[round(float(x), 6) for x in pums.caution_mix()],
                caution_drawn=[round(float(x), 6) for x in np.bincount(caution, minlength=5) / len(caution)],
                caution_words=list(pums.CAUTION), caution_answer=list(pums.CAUTION_ANSWER),
                church=round(float(p["church"][home].mean()), 6), weekend_work=round(float(p["weekend_work"][worker].mean()), 6),
                no_car=round(float(p["no_car"][home].mean()), 6), errands=round(float(p["errands_difficulty"][home & (age >= 15)].mean()), 6),
                college_mode=[round(float(x), 6) for x in np.bincount(college, minlength=3) / max(len(college), 1)],
                blocks=len(P["blocks"]), blocks_with_homes=int(sum(1 for x in P["blocks"].values() if x["occupied"] > 0)),
                farm=round(float(p["farm"][home].mean()), 6),
                nursing=int((inst & (age >= 65)).sum()), other_institution=int((inst & (age < 65)).sum()),   # as locations.py places them
                group_home=int(dorm.sum()), workers=int(p["employed"].sum()),
                works_from_home=int(wfh.sum()), works_at_home=int(at_home.sum()),
                works_away=int(goes.sum()), works_outside=int(outside.sum()),
                self_employed=int(w["self_employed"].sum()), carpool=int((p["jwrip"] >= 2).sum()),
                work_teams=int((pt == L.WORK).sum()), stores=len(v["store"]["blocks"]), restaurants=len(v["restaurant"]["blocks"]),
                recreation=len(v["recreation"]["blocks"]), clinics=len(v["medical"]["blocks"]),
                schools=len({int(x) for x in w["school"] if x >= 0}), pupils=int(pupil.sum()),
                private_elsewhere=int((w["school"] == -2).sum()), college=int(coll.sum()),
                classrooms=int((pt == L.SCHOOL).sum()), social_groups=len(g),
                social_group_people=round(float(np.mean(group_people)), 1), congregations=int(loc["n_congregations"]),
                cars=int((pt == L.CAR).sum()))

def spread(name):
    """How the fall schedules differ between people: adults at home (18+) by the days of their healthy week with time
    out with others, overall and by their household's caution; college students' hours at school on a healthy weekday,
    by how they take their classes."""
    S = ROOT / "counties" / name.lower() / "schedules"
    s = np.load(S / "sched_base.npy", mmap_mode="r"); p = np.load(S / "sched_base.pop.npz", allow_pickle=True)
    adult = (p["lives"] == "home") & (p["age"] >= 18)
    days = np.isin(np.asarray(s[adult, :7]), OUT_WITH_OTHERS).any(2).sum(1)
    caution = p["caution"][adult]
    coll = (p["lives"] == "home") & (p["college_mode"] >= 0)
    hrs = (np.asarray(s[coll, :5]) == SCHOOL).sum(2).mean(1) * 0.5
    return dict(no_outing=round(float((days == 0).mean()), 6), days_out=round(float(days.mean()), 2),
                days_by_caution=[round(float(days[caution == k].mean()), 2) for k in range(5)],
                none_by_caution=[round(float((days[caution == k] == 0).mean()), 6) for k in range(5)],
                college_hours=[round(float(hrs[p["college_mode"][coll] == k].mean()), 2) for k in range(3)])

def diaries(A=None):
    """The fall schedules of both counties against the fall 2020 time-use diaries (compare_atus.summary), and the
    numbers in the prompt's paragraph of diary facts (compare_atus.facts)."""
    out = {}
    for name in COUNTIES:
        county, _, _, _, _, ca = modules(name)
        s, A, _ = ca.summary(county.SCHED_BASE, A)
        s["marks"] = [dict(name=a, ok=bool(b), value=c) for a, b, c in s["marks"]]
        out[name] = s
    _, _, _, _, _, ca = modules("Sanilac")
    out["facts"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in ca.facts().items()}
    out["window"] = list(ca.WINDOW)
    w0, out["by_month"] = ca.WINDOW, []          # the same diaries month by month, up to the order (why the season)
    for a, b in (("20200901", "20200930"), ("20201001", "20201031"), ("20201101", "20201117")):
        ca.WINDOW = (a, b); f = ca.facts()
        out["by_month"].append(dict(window=[a, b], days_with_others=round(f["days_with_others"], 4), n=f["n"]))
    ca.WINDOW = w0
    return out

def stability(name):
    """The whole fit and forecast again: with seeds 100-199 (other starting infections and places), and with the second
    draw of the schedules (its own place risks)."""
    d = results(name); out = {}
    for tag, f in (("seeds100", "run_experiment_seeds100.npz"), ("draw2", "run_experiment_d2.npz")):
        if not (d / f).exists(): continue
        r = np.load(d / f); T, F, NW = r["target"], int(r["fit_weeks"]), len(r["target"])
        b, pl = r["base"][:, F:].sum(1), r["pol"][:, F:].sum(1); on = b > 0
        out[tag] = dict(kappa=round(float(r["kappa"]), 4), runs=int(r["base"].shape[0]),
                        rmse={k: dict(fit=round(rmse(w, T, 0, F)), pred=round(rmse(w, T, F, NW)))
                              for k, w in (("agent", r["base"].mean(0)), ("agent_order", r["pol"].mean(0)))},
                        order_effect=round(float(r["order_effect"]) * 100, 1),
                        runs_lower=round(float(np.mean(pl[on] < b[on])) * 100))
    return out

def county(name):
    d = results(name); r = np.load(d / "run_experiment.npz"); x = np.load(d / "xgb.npz"); dg = np.load(d / "diagnose.npz")
    T, F, NW = r["target"], int(r["fit_weeks"]), len(r["target"])
    pop = int(np.load(ROOT / "counties" / name.lower() / "schedules" / "sched_base.pop.npz", allow_pickle=True)["age"].size)
    models = dict(seir=r["sir"], xgb=x["xgb"], agent=r["base"].mean(0), agent_order=r["pol"].mean(0),
                  seir_order=r["sir_order"], seir_order_lo=r["sir_order_lo"], seir_order_hi=r["sir_order_hi"],
                  seir_outside=r["sir_outside"], seir_outside_order=r["sir_outside_order"])
    lo, hi = np.percentile(r["pol"], [2.5, 97.5], 0)
    S = list(dg["settings"]); base_w, pol_w = dg["weekly_by_setting_base"], dg["weekly_by_setting_pol"]
    share = base_w.sum(0) / base_w.sum(); change = pol_w[F:].sum(0) - base_w[F:].sum(0)
    b, p = r["base"][:, F:].sum(1), r["pol"][:, F:].sum(1); on = b > 0
    peak = int(np.argmax(T))
    # the forecast weeks before the order can reach reported cases: where the two versions' runs are still identical
    pre = next(k for k in range(NW) if not np.array_equal(r["base"][:, k], r["pol"][:, k]))
    assert F < pre < NW and np.array_equal(r["base"][:, :pre], r["pol"][:, :pre])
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
        rmse={k: dict(fit=None if k == "xgb" else round(rmse(w, T, 0, F)), pred=round(rmse(w, T, F, NW)),
                      before=round(rmse(w, T, F, pre)), after=round(rmse(w, T, pre, NW)))
              for k, w in models.items()},
        weeks_before_order=pre - F, first_order_week=str(r["dates"][pre]),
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
        hours={str(pl): dict(fall=round(float(a), 2), nov18=round(float(c), 2), change=round((float(c) / float(a) - 1) * 100) if float(a) > 0 else None)
               for pl, a, c in zip(dg["hours_places"], dg["hours_fall"], dg["hours_nov18"])},
        who=parse_who((d / "diagnose.txt").read_text()), out_with_others=out_with_others(name), schedules=schedules(name),
        check_start=parse_start((d / "check_start.txt").read_text()),
        check_seir_params=parse_seir_params((d / "check_seir_params.txt").read_text()),
        check_place_split=parse_place_split((d / "check_place_split.txt").read_text()),
        check_sar=parse_sar((d / "check_sar.txt").read_text()),
        check_fit_scale=parse_fit_scale((d / "check_fit_scale.txt").read_text()), stability=stability(name),
        outside=outside_facts(name),
        old_test=window(name, "run_experiment_fit1118.npz", "xgb_fit1118.npz"),
        nooutside=window(name, "run_experiment_nooutside.npz", "xgb.npz"),
        nooutside_old_test=window(name, "run_experiment_nooutside_fit1118.npz", "xgb_fit1118.npz"),
        season=window(name, "run_experiment_season.npz", "xgb.npz"),
        season_old_test=window(name, "run_experiment_season_fit1118.npz", "xgb_fit1118.npz"))

def outside_facts(name):
    """The infections from outside the county (outside.py), checked: every result file has them except version 2's
    (_nooutside: run_experiment.py saves SEIR's reference with them only when they are on). And how fast the state's
    cases rose against the county's over the three weeks before the forecast (the weeks the fit cannot follow)."""
    import datetime as dt
    for f in sorted(results(name).glob("run_experiment*.npz")):
        assert ("eps" in np.load(f).files) == ("_nooutside" not in f.name), f"{name}: {f.name} does not match its name"
    r = np.load(results(name) / "run_experiment.npz"); F = int(r["fit_weeks"])
    modules(name); import data, importlib; importlib.reload(data)
    w = [dt.date.fromisoformat(str(d)) for d in r["dates"]]
    week = lambda cum, d: cum[max(x for x in cum if x <= d + dt.timedelta(6))] - cum[max(x for x in cum if x < d)]
    st = data._cum(None); a, b = F - 3, F
    assert np.allclose([week(data._cum(data.COUNTY), d) for d in w], r["reported"]), f"{name}: the county's weeks differ"
    return dict(eps=round(float(r["eps"]), 3), at_work=round(float(r["at_work"]), 2), at_school=round(float(r["at_school"]), 2),
                share_first=round(float(r["outside_share"][0]) * 100, 3), share_last=round(float(r["outside_share"][-1]) * 100, 3),
                rise_from=str(w[a]), rise_to=str(w[b]), state_rise=round(week(st, w[b]) / week(st, w[a]), 1),
                county_rise=round(float(r["reported"][b] / r["reported"][a]), 1))

def season_facts(name):
    """The season of each result file, checked: SEIR's stored curve must come out again with season.py's factor, none
    for the main run and the published strength for the season runs (run_all.sh: SEASON=1)."""
    import datetime as dt, importlib
    cty = modules(name)[0]
    import data, season, sir
    importlib.reload(data); importlib.reload(sir)
    g0 = season.GAMMA
    for f, g in (("run_experiment.npz", 0.0), ("run_experiment_season.npz", season.PUBLISHED),
                 ("run_experiment_season_fit1118.npz", season.PUBLISHED), ("run_experiment_fit1118.npz", 0.0),
                 ("run_experiment_nooutside.npz", 0.0), ("run_experiment_nooutside_fit1118.npz", 0.0)):
        if not (results(name) / f).exists(): continue
        r = np.load(results(name) / f); NW = len(r["target"]); season.GAMMA = g
        w = sir.weekly(sir.run(float(r["beta"]), cty.POP, NW * 7, float(r["immune"]), int(r["seeds"]), float(r["infectious"])), NW)
        season.GAMMA = g0
        assert np.allclose(w, r["sir"], rtol=1e-3), f"{name}: {f} was not made with the season its name says"
    r = np.load(results(name) / "run_experiment.npz"); last = len(r["target"]) * 7 - 1
    d0 = dt.date.fromisoformat(str(r["dates"][0])) - dt.timedelta(days=int(r["lag"])); P = season.PUBLISHED
    rise = lambda: (1 + P * np.cos(2 * np.pi * ((d0 - dt.date(d0.year, 1, 1)).days + last) / 365.25)) / \
                   (1 + P * np.cos(2 * np.pi * (d0 - dt.date(d0.year, 1, 1)).days / 365.25)) - 1
    return dict(gamma=P, lower=round(2 * P / (1 + P) * 100, 1), first_day=str(d0),
                last_day=str(d0 + dt.timedelta(days=last)), rise=round(float(rise()) * 100))

def run_record():
    t = (ROOT / "results" / "run_all.log").read_text()
    steps = re.findall(r"^\d\d:\d\d (\w+) (\w+) done \((\d+) min\)", t, re.M)
    return dict(started=re.search(r"started (.*)", t)[1], versions=re.search(r"^python3 .*$", t, re.M)[0],
                schedules={path: md5 for md5, path in re.findall(r"^\s+([0-9a-f]{32})\s+(counties/\w+/schedules/sched_\w+\.npy)", t, re.M)},
                minutes=sum(int(s[2]) for s in steps), steps=[dict(county=s[0], step=s[1], minutes=int(s[2])) for s in steps])

def prompts():
    """The prompt as the model read it: the general part, the diary facts, both situations, and the profiles of three
    residents (a worker, a retiree, a high-school student), from the files the schedules were written from."""
    import ast, collections
    _, _, _, profiles, _, _ = modules("Sanilac")
    import places as PL
    gen = (ROOT / "src" / "schedules" / "generate.py").read_text()
    system = ast.literal_eval(re.search(r"SYS = (\(.*?\))\n\ndef no_school", gen, re.S).group(1))
    p = dict(np.load(ROOT / "counties" / "sanilac" / "schedules" / "sched_base.pop.npz", allow_pickle=True)); n = len(p["age"])
    P = PL.load(); w = world_of(p)
    hh = collections.defaultdict(list)
    for i, h in enumerate(p["hid"]):
        if p["lives"][i] == "home": hh[int(h)].append(i)
    home = lambda i: p["lives"][i] == "home"
    picks = [next(i for i in range(n) if home(i) and p["employed"][i] and p["essential"][i] and 30 <= p["age"][i] <= 55
                  and p["hours"][i] >= 35 and p["arrive"][i] >= 0 and not p["weekend_work"][i]),
             next(i for i in range(n) if home(i) and p["age"][i] >= 65 and not p["employed"][i]),
             next(i for i in range(n) if home(i) and p["student"][i] and 15 <= p["age"][i] <= 17 and 11 <= p["grade"][i] <= 14)]
    data = ROOT / "counties" / "sanilac" / "data"
    return dict(system=system, diary=(ROOT / "data" / "diary_facts_fall2020.txt").read_text().strip(),
                fall=(data / "situation_fall2020.txt").read_text().strip(), nov18=(data / "situation_nov18.txt").read_text().strip(),
                examples=[profiles.text(p, i, [j for j in hh[int(p["hid"][i])] if j != i], P, w) for i in picks])

if __name__ == "__main__":
    facts = {name: dict(county(name), people=people(name), spread=spread(name)) for name in COUNTIES}
    facts["run"] = run_record(); facts["prompts"] = prompts(); facts["diaries"] = diaries()
    facts["season"] = [season_facts(name) for name in COUNTIES][0]
    out = Path(__file__).resolve().parent / "facts.json"
    out.write_text(json.dumps(facts, indent=1))
    print("->", out)
