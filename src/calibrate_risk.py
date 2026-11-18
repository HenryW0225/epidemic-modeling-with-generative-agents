"""Set each place type's risk from its measured secondary attack rate (SAR).

SAR = the share of people who shared a place with an infected person and caught it
there. Contacts' age-specific susceptibility is included, as in sim.py.
For every place type we find the risk (transmission rate per day together)
at which the model's SAR equals the measured one. The model's SAR is computed from
the real schedules: sampled people go through a full infection, and everyone in the
same place at the same time accumulates exposure by sim.py's rule (infectiousness-
weighted share of the people present x risk x time). Contacts use their healthy schedules.

Measured SARs (pooled):
    home        21.1%  Thompson et al. 2021, Clin Infect Dis 73:e754, Table 1 (households)
    work         1.9%  same, workplaces
    healthcare   3.6%  same, healthcare settings
    gathering    5.9%  same, social gatherings with family and friends
    shop         1.2%  same, casual close contacts
    church       1.2%  same, casual close contacts (a congregation is mostly casual contact)
    car          5.0%  same, travel
    school       0.7%  Hershow et al. 2021, MMWR 70:442 (elementary schools, masks, Dec 2020-Jan 2021)
    care home    no pooled SAR exists (Thompson et al. 2021): residents live there, so it
                 uses the home risk; checked against outbreak sizes instead.

    COUNTY=sanilac python3 src/calibrate_risk.py      -> counties/sanilac/results/risk_values.json
"""
import datetime as dt, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import county, data, locations as L, sim

TARGET = {L.HOME: 0.211, L.WORK: 0.019, L.HEALTH: 0.036, L.GATHER: 0.059,
          L.SHOP: 0.012, L.CHURCH: 0.012, L.CAR: 0.050, L.SCHOOL: 0.007}
SOURCE = {L.HOME: "Thompson et al. 2021, Clin Infect Dis 73:e754, Table 1: households",
          L.WORK: "Thompson et al. 2021: workplaces",
          L.HEALTH: "Thompson et al. 2021: healthcare settings",
          L.GATHER: "Thompson et al. 2021: social gatherings with family and friends",
          L.SHOP: "Thompson et al. 2021: casual close contacts",
          L.CHURCH: "Thompson et al. 2021: casual close contacts (a congregation is mostly casual contact)",
          L.CAR: "Thompson et al. 2021: travel",
          L.SCHOOL: "Hershow et al. 2021, MMWR 70:442: elementary schools with masks",
          L.CARE: "no pooled SAR exists (Thompson et al. 2021); residents live there, so same as home"}
START = data.START - dt.timedelta(days=data.REPORT_LAG)   # same calendar as the experiment (infection time)
N_INDEX = 8000

def exposures(pop, loc, sched, dz, rng):
    """For sampled index cases: every contact's total exposure X and susceptibility, by place type."""
    n = len(pop["age"]); rows = np.arange(n); age = np.asarray(pop["age"], int)
    student = np.asarray(pop["student"], bool)
    glob, n_loc, ptype, places = sim.build_places(pop, loc, np.random.default_rng(0))
    churchgoer = np.asarray(pop["church"], bool)
    commutes = (loc["vehicle"] > 1) & (loc["transit_min"] > 0)
    susc = sim.by_age(sim.SUSCEPTIBILITY, age); clin = sim.by_age(sim.CLINICAL, age)
    g0 = places["gather0"]
    pat = {}
    def pattern(date):                                       # where everyone is that day, healthy schedules
        if date not in pat:                                  # (gathering groups change every day, as in sim.py)
            healthy, weekend, sunday = sim.day_slots(date, student)
            day = sched[rows, healthy].astype(np.int64)
            at_church = churchgoer & sunday; gkey = rng.random(n)
            cb = sim.church_blocks(day, at_church)
            where = np.stack([sim.place_now(glob, places, day[:, b], b, cb[:, b], gkey) for b in range(sim.BLOCKS)], 1)
            order = np.argsort(where, axis=0, kind="stable")
            srt = np.take_along_axis(where, order, axis=0)
            works = (day == sim.W).any(1) & commutes
            pat[date] = (healthy, weekend, order, srt, works, at_church, where)
        return pat[date]
    shed_of = {sim.P: dz.shed_presymp, sim.IA: dz.shed_asymp, sim.IM: dz.shed_mild,
               sim.IS: dz.shed_sick, sim.IR: dz.shed_recover}
    pairs = {k: [] for k in range(len(L.PLACES))}
    for i in rng.choice(n, N_INDEX, replace=False):
        X = {}
        state, timer, d = sim.E, rng.exponential(dz.latent), int(rng.integers(0, 56))
        while state != sim.R:
            if state in shed_of:
                healthy, weekend, order, srt, works, at_church, where = pattern(START + dt.timedelta(d))
                own = sim.day_letters(sched, np.array([i]), healthy[i:i + 1], np.array([sim.SCHED_OF_STATE[state]]),
                                      weekend)[0].astype(np.int64)
                ch = sim.church_blocks(own[None, :], at_church[i:i + 1])[0]
                nb, base = places["neigh"][i], glob[i, own]
                for b in range(sim.BLOCKS):
                    # places split into groups (gatherings, church, shops): the index's own group if they were in the
                    # same gathering, congregation or shop when healthy; otherwise, as sim.py would place them, a group
                    # of the usual size drawn from the people there
                    if ch[b]: lo_id, width, size = places["church0"] + nb * sim.MAX_CASUAL, sim.MAX_CASUAL, sim.CASUAL_GROUP
                    elif own[b] == sim.O: lo_id, width, size = g0 + nb * sim.MAX_GROUPS, sim.MAX_GROUPS, sim.GATHER_GROUP
                    elif base[b] < len(places["shop_index"]) and places["shop_index"][base[b]] >= 0:
                        lo_id = places["shop0"] + places["shop_index"][base[b]] * sim.MAX_CASUAL
                        width, size = sim.MAX_CASUAL, sim.CASUAL_GROUP
                    else: lo_id = None
                    if lo_id is None or lo_id <= where[i, b] < lo_id + width:
                        pid = base[b] if lo_id is None else where[i, b]
                        lo, hi = np.searchsorted(srt[:, b], [pid, pid + 1]); who = order[lo:hi, b]
                    else:
                        pid = lo_id
                        lo, hi = np.searchsorted(srt[:, b], [lo_id, lo_id + width]); there = order[lo:hi, b]
                        there = there[there != i]
                        who = rng.choice(there, min(size - 1, len(there)), replace=False)
                    who = who[who != i]
                    if not len(who): continue
                    v = shed_of[state] * sim.DT / (len(who) + 1)
                    acc = X.setdefault(ptype[pid], {})
                    for j in who: acc[j] = acc.get(j, 0.0) + v
                if commutes[i] and (own == sim.W).any():             # their own work day, as in sim.py
                    v_ = loc["transit"]
                    who = np.flatnonzero(works & (v_ == v_[i])); who = who[who != i]
                    acc = X.setdefault(L.CAR, {})
                    for j in who:
                        acc[j] = acc.get(j, 0.0) + shed_of[state] * loc["transit_min"][j] / 1440.0 / (len(who) + 1)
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

if __name__ == "__main__":
    pop = dict(np.load(county.POP_FILE, allow_pickle=True))
    loc = L.assign(pop, np.random.default_rng(1))                 # same places as the experiment
    sched = sim.load_schedules(county.SCHED_BASE)
    dz = sim.Disease(risk=(1.0,) * len(L.PLACES))
    X = exposures(pop, loc, sched, dz, np.random.default_rng(2020))
    out = {}
    for k, name in enumerate(L.PLACES):
        if k in TARGET:
            r = solve(*X[k], TARGET[k])
            out[name] = dict(rate=round(r, 4), sar_target=TARGET[k], source=SOURCE[k], contact_pairs=int(len(X[k][0])))
            print(f"{name:11s} SAR {TARGET[k]:5.1%} -> risk {r:7.4f} per day together   ({len(X[k][0]):,} contact pairs)")
    out["care home"] = dict(rate=out["home"]["rate"], sar_target=None, source=SOURCE[L.CARE], contact_pairs=0)
    print(f"{'care home':11s} same as home -> risk {out['care home']['rate']:7.4f}")
    out = {p: out[p] for p in L.PLACES}
    sim.RISK_FILE.write_text(json.dumps(out, indent=2) + "\n")
    print("->", sim.RISK_FILE)
