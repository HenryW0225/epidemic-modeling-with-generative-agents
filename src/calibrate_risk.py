"""Set each place type's risk from its measured secondary attack rate (SAR).

SAR = the share of people who shared a place with an infected person and caught it there. Contacts' age-specific
susceptibility is included, as in sim.py. For every place type we find the risk (transmission rate per day together)
at which the model's SAR equals the measured one. The model's SAR is computed from the real schedules: sampled people
go through a full infection, living the days of their health state, and everyone in the same place at the same time
(as sim.py places them, on one draw of the places, everyone else on their healthy days) accumulates exposure by sim.py's
rule: the index case's infectiousness / (the people there + those we do not simulate) x risk x time.

Measured SARs (pooled):
    home        21.1%  Thompson et al. 2021, Clin Infect Dis 73:e754, Table 1 (households)
    work         1.9%  same, workplaces
    healthcare   3.6%  same, healthcare settings
    gathering    5.9%  same, social gatherings with family and friends (visits and group gatherings)
    restaurant   1.2%  same, casual close contacts (the people at other tables and the staff)
    store        1.2%  same, casual close contacts
    church       1.2%  same, casual close contacts (a congregation is mostly casual contact)
    recreation   1.2%  same, casual close contacts
    car          5.0%  same, travel
    school       0.7%  Hershow et al. 2021, MMWR 70:442 (elementary schools, masks, Dec 2020-Jan 2021)
    care home    no pooled SAR exists (Thompson et al. 2021): residents live there, so it uses the home risk

    COUNTY=sanilac python3 src/calibrate_risk.py      -> counties/sanilac/results/risk_values.json
"""
import datetime as dt, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import county, data, locations as L, sim

TARGET = {L.HOME: 0.211, L.WORK: 0.019, L.HEALTH: 0.036, L.GATHER: 0.059, L.FOOD: 0.012, L.STORE: 0.012,
          L.CHURCH: 0.012, L.REC: 0.012, L.CAR: 0.050, L.SCHOOL: 0.007}
SOURCE = {L.HOME: "Thompson et al. 2021, Clin Infect Dis 73:e754, Table 1: households",
          L.WORK: "Thompson et al. 2021: workplaces",
          L.HEALTH: "Thompson et al. 2021: healthcare settings",
          L.GATHER: "Thompson et al. 2021: social gatherings with family and friends",
          L.FOOD: "Thompson et al. 2021: casual close contacts (the people at other tables and the staff)",
          L.STORE: "Thompson et al. 2021: casual close contacts",
          L.CHURCH: "Thompson et al. 2021: casual close contacts (a congregation is mostly casual contact)",
          L.REC: "Thompson et al. 2021: casual close contacts",
          L.CAR: "Thompson et al. 2021: travel",
          L.SCHOOL: "Hershow et al. 2021, MMWR 70:442: elementary schools with masks",
          L.CARE: "no pooled SAR exists (Thompson et al. 2021); residents live there, so same as home"}
START = data.START - dt.timedelta(days=data.REPORT_LAG)   # same calendar as the experiment (infection time)
N_INDEX = 8000

def place_of(world, ctx, i, letter, b, count):
    """Where person i would be with this letter: ('place', id) or ('pool', type, venue), as World.place_now places
    everyone (count: people per place in this half hour, to see whether their household is hosting a visit)."""
    loc = world.loc; h = loc["hh"][i]
    if letter == sim.W:
        if world.staff_type[i] >= 0: return ("pool", int(world.staff_type[i]), int(world.staff_venue[i]))
        return ("place", int(loc["work"][i]))
    if letter == sim.SC and loc["school"][i] >= 0: return ("place", int(loc["school"][i]))
    if letter == sim.M: return ("place", int(ctx["med_team"][i]))
    grp = loc["group"][h]
    if letter == sim.G and grp >= 0: return ("place", int(loc["gather"][grp]))
    if letter == sim.V and grp >= 0:
        host = ctx["host"][h]
        if host < 0:                                   # not visiting when well: a household of the group at random
            cand = loc["group_hh"][grp]; cand = cand[(cand >= 0) & (cand != h)]
            if not len(cand): return ("place", int(loc["gather"][grp]))
            host = cand[np.random.default_rng(i * 48 + b).integers(len(cand))]
        return ("place", int(loc["visit"][host]))
    for lt, kind, t in ((sim.C, "store", L.STORE), (sim.F, "restaurant", L.FOOD), (sim.EX, "recreation", L.REC)):
        if letter == lt: return ("pool", t, int(ctx[kind][h]))
    if letter == sim.PR and loc["congregation"][h] >= 0: return ("pool", L.CHURCH, int(loc["congregation"][h]))
    if loc["visit"][h] >= 0 and count[loc["visit"][h]] > 0: return ("place", int(loc["visit"][h]))   # hosting
    return ("place", int(loc["home"][i]))

def exposures(pop, sched, dz, rng):
    """For sampled index cases: every contact's total exposure X and susceptibility, by place type."""
    n = len(pop["age"]); rows = np.arange(n); age = np.asarray(pop["age"], int)
    student = np.asarray(pop["student"], bool)
    world = sim.World(pop, np.random.default_rng(0))
    susc = sim.by_age(sim.SUSCEPTIBILITY, age); clin = sim.by_age(sim.CLINICAL, age)
    transit, tmin = world.loc["transit"], world.loc["transit_min"]
    commutes = (transit >= 0) & (tmin > 0)
    pat = {}
    def pattern(date):                                       # everyone on their healthy day (cached per date)
        if date not in pat:
            healthy, weekend = sim.day_slots(date, student)
            day = sched[rows, healthy].astype(np.int64)
            ctx = world.day(day, rng)
            where = np.stack([world.place_now(day[:, b], ctx) for b in range(sim.BLOCKS)], 1)
            order = np.argsort(where, axis=0, kind="stable")
            srt = np.take_along_axis(where, order, axis=0)
            works = (day == sim.W).any(1) & commutes
            pat[date] = (healthy, weekend, day, ctx, where, order, srt, works)
        return pat[date]
    shed_of = {sim.P: dz.shed_presymp, sim.IA: dz.shed_asymp, sim.IM: dz.shed_mild,
               sim.IS: dz.shed_sick, sim.IR: dz.shed_recover}
    pairs = {k: [] for k in range(len(L.PLACES))}
    for i in rng.choice(n, N_INDEX, replace=False):
        X = {}
        state, timer, d = sim.E, rng.exponential(dz.latent), int(rng.integers(0, 56))
        while state != sim.R:
            if state in shed_of:
                healthy, weekend, day, ctx, where, order, srt, works = pattern(START + dt.timedelta(d))
                own = sim.day_letters(sched, np.array([i]), healthy[i:i + 1], np.array([sim.SCHED_OF_STATE[state]]),
                                      weekend)[0].astype(np.int64)
                for b in range(sim.BLOCKS):
                    count = None
                    if own[b] == day[i, b]:                     # where they would have been when well
                        pid = where[i, b]; lo, hi = np.searchsorted(srt[:, b], [pid, pid + 1])
                        who = order[lo:hi, b]; ntot = hi - lo
                    else:
                        count = np.bincount(where[:, b], minlength=world.n_places) if count is None else count
                        p = place_of(world, ctx, i, own[b], b, count)
                        if p[0] == "place":
                            pid = p[1]; lo, hi = np.searchsorted(srt[:, b], [pid, pid + 1])
                            who = order[lo:hi, b]; ntot = hi - lo + 1
                        else:                                   # a venue: a group of the usual size from those there
                            t, v = p[1], p[2]; base = world.pool[t][0] + v * sim.CAP[t]; pid = base
                            lo, hi = np.searchsorted(srt[:, b], [base, base + sim.CAP[t]])
                            there = order[lo:hi, b]; there = there[there != i]
                            size = sim.CASUAL_GROUP
                            who = rng.choice(there, min(size - 1, len(there)), replace=False); ntot = len(who) + 1
                    who = who[who != i]
                    if not len(who): continue
                    val = shed_of[state] * sim.DT / (ntot + world.virt[pid])
                    acc = X.setdefault(int(world.ptype[pid]), {})
                    for j in who: acc[j] = acc.get(j, 0.0) + val
                if commutes[i] and (own == sim.W).any():             # their own work day, as in sim.py
                    who = np.flatnonzero(works & (transit == transit[i])); who = who[who != i]
                    if len(who):
                        acc = X.setdefault(L.CAR, {})
                        den = len(who) + 1 + world.virt[transit[i]]
                        for j in who: acc[j] = acc.get(j, 0.0) + shed_of[state] * tmin[j] / 1440.0 / den
            timer -= 1.0; d += 1
            if timer <= 0:                                       # same progression as sim.py
                if state == sim.E:
                    if rng.random() < clin[i]: state, timer = sim.P, rng.exponential(dz.presymp)
                    else: state, timer = sim.IA, rng.exponential(dz.asymp_days)
                elif state == sim.P: state, timer = sim.IM, rng.exponential(dz.mild)
                elif state == sim.IM: state, timer = sim.IS, rng.exponential(dz.sick)
                elif state == sim.IS: state, timer = sim.IR, rng.exponential(dz.recover)
                else: state = sim.R
        for k, acc in X.items():
            js = np.fromiter(acc.keys(), np.int64)
            pairs[k].append((np.fromiter(acc.values(), float), susc[js]))
    return {k: (np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v])) if v
            else (np.zeros(0), np.zeros(0)) for k, v in pairs.items()}

def solve(x, sus, target):
    """Risk r with mean(1 - exp(-r * susceptibility * x)) = target."""
    lo, hi = 1e-6, 1e4
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if np.mean(-np.expm1(-mid * sus * x)) < target: lo = mid
        else: hi = mid
    return float(np.sqrt(lo * hi))

def main(sched_file=county.SCHED_BASE, out_file=sim.RISK_FILE):
    pop = dict(np.load(county.POP_FILE, allow_pickle=True))
    sched = sim.load_schedules(sched_file)
    dz = sim.Disease(risk=(1.0,) * len(L.PLACES))
    X = exposures(pop, sched, dz, np.random.default_rng(2020))
    out = {}
    for k, name in enumerate(L.PLACES):
        if k in TARGET:
            r = solve(*X[k], TARGET[k]) if len(X[k][0]) else float("nan")
            out[name] = dict(rate=round(r, 4), sar_target=TARGET[k], source=SOURCE[k], contact_pairs=int(len(X[k][0])))
            print(f"{name:11s} SAR {TARGET[k]:5.1%} -> risk {r:8.4f} per day together   ({len(X[k][0]):,} contact pairs)")
    out["care home"] = dict(rate=out["home"]["rate"], sar_target=None, source=SOURCE[L.CARE], contact_pairs=0)
    print(f"{'care home':11s} same as home -> risk {out['care home']['rate']:8.4f}")
    out = {p: out[p] for p in L.PLACES}
    Path(out_file).write_text(json.dumps(out, indent=2) + "\n")
    print("->", out_file)

if __name__ == "__main__":
    main(*sys.argv[1:3])
