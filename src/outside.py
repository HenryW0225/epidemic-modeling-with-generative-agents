"""Infections from outside the county, in the main run since version 3 (added November 24, 2026, after Wael's review;
OUTSIDE=0 runs version 2's way, run_experiment_nooutside.npz): the people we do not simulate are as infectious as the
rest of Michigan at the time, instead of as the county's own people.

The people we do not simulate (locations.py) are the coworkers of residents who work outside the county, coworkers from
other counties at the county's workplaces, the other riders of shared rides, classmates at schools outside the county
and at college, and nursing staff from elsewhere. In version 2 they were as infectious as the county's own workers at
work or students at school at that time. Now they are as infectious as Michigan's people were:

    Michigan's infections a day   the state's reported cases a week (NYT) / Michigan's detection rate (the same rate as
                                  the county's, data.py), moved back by the reporting delay, spread evenly over the week
    infectious that day           the infections of the days from the latent time to the latent time plus the infectious
                                  time before it (SEIR's periods, the agent model's disease), over the state's people
    at work or at school          times the share of an infection's infectiousness spent at work (at school), against a
                                  healthy person (at_work_school: the stages' lengths and infectiousness, and how much
                                  work or school the residents' own schedules have on mild, sick and recovering days
                                  against healthy weekdays; the sick stay home, as the county's own do)

Only cases reported in full before the forecast starts are used (data.FIT_END); later days keep the last known week's
infections, so a forecast uses nothing a forecaster would not have had then. Nothing is fitted.

SEIR with the same infections from outside (a reference row; the SEIR baseline stays the usual one): a share eps of
each resident's contact is with people we do not simulate, as infectious as Michigan's people: in the agent model's
places, the share of the residents' contact, weighted by each place's risk, that is with them (one draw of the places,
the healthy week).
"""
import datetime as dt, os
import numpy as np
import data, locations as L, sim, sir

ON = os.environ.get("OUTSIDE", "1") != "0"     # OUTSIDE=0: version 2's way (the county's own infectiousness)
TAG = "" if ON else "_nooutside"               # in the results' file names

def daily_infections(first_day, days):
    """Michigan's infections on each of `days` days from first_day (infection dates)."""
    cum = data._cum(None)
    last = data.FIT_END - dt.timedelta(7)                 # the last week reported in full before the forecast starts
    weeks, d = [], data.START - dt.timedelta(weeks=6)     # Wednesday weeks, as data.weekly() counts the county's
    while d <= last:
        weeks.append(d); d += dt.timedelta(7)
    cases = [max(cum[max(x for x in cum if x <= w + dt.timedelta(6))] - cum[max(x for x in cum if x < w)], 0) for w in weeks]
    per_day = np.array(cases, float) / data.detection_rate(weeks) / 7
    out = np.zeros(days)
    for i in range(days):
        rep = first_day + dt.timedelta(days=i + data.REPORT_LAG)          # reported in the week holding this day
        k = (rep - weeks[0]).days // 7
        out[i] = per_day[min(max(k, 0), len(weeks) - 1)]                  # later weeks: the last known one
    return out

def infectious_share(day0, days, latent=sir.LATENT, infectious=None):
    """Share of Michigan's people infectious on each simulated day day0 + t (t = 0 .. days - 1)."""
    full = int(np.floor(infectious)); frac = infectious - full; lat = int(round(latent))
    off = lat + full + 1                                  # inf[i] is day0 + (i - off)
    inf = daily_infections(day0 - dt.timedelta(days=off), days + off)
    out = np.zeros(days)
    for t in range(days):
        out[t] = sum(inf[t - lat - j + off] for j in range(full)) + frac * inf[t - lat - full + off]
    return out / data.STATE_POP

def at_work_school(pop, sched, dz):
    """(at work, at school): an infection's infectiousness spent at work (school) against a healthy person's, from the
    stages (sim.Disease, the share symptomatic by age) and the residents' schedules: blocks at work (school) on the
    mild, sick and recovering weekdays of the people who work (go to school) on healthy weekdays."""
    p = float(sim.by_age(sim.CLINICAL, pop["age"].astype(int)).mean()); Ls = sim.stage_days
    out = []
    for letter in (sim.W, sim.SC):
        who = (sched[:, :5] == letter).any((1, 2))
        healthy = (sched[who, :5] == letter).sum((1, 2)).mean() / 5
        mild, sick, rec = ((sched[who, d] == letter).sum(1).mean() / healthy for d in sim.SICK_DAYS[1:])
        sym = (Ls(dz.presymp) * dz.shed_presymp + Ls(dz.mild) * dz.shed_mild * mild + Ls(dz.sick) * dz.shed_sick * sick
               + Ls(dz.recover) * dz.shed_recover * rec)
        out.append(float((p * sym + (1 - p) * Ls(dz.asymp_days) * dz.shed_asymp) / sim.mean_infectious_days(pop["age"], dz)))
    return tuple(out)

def series(day0, days, pop, sched, dz=None):
    """What the simulation and SEIR use: Michigan's share infectious each day (all), and at work and at school."""
    dz = dz or sim.Disease()
    share = infectious_share(day0, days, infectious=sim.mean_infectious_days(pop["age"], dz))
    aw, asc = at_work_school(pop, sched, dz)
    return dict(all=share, work=share * aw, school=share * asc, at_work=aw, at_school=asc)

def eps(pop, sched, risk, seed=2020):
    """Share of the residents' contact, weighted by each place's risk, that is with people we do not simulate: one draw
    of the places (locations.assign), the healthy week, counted as sim.World.foi counts the people in a place."""
    world = sim.World(pop, np.random.default_rng(seed)); rng = np.random.default_rng(seed + 1)
    rate = np.asarray(risk, float)
    transit, cmin = world.loc["transit"], world.loc["transit_min"]
    commutes = (transit >= 0) & (cmin > 0); tv = world.virt[np.maximum(transit, 0)] * commutes
    them = everyone = 0.0
    for d in range(7):
        day = sched[:, d]; ctx = world.day(day, rng)
        for b in range(sim.BLOCKS):
            here = world.place_now(day[:, b].astype(np.int64), ctx)
            tot = np.bincount(here, minlength=world.n_places).astype(float)[here]; v = world.virt[here]
            r = rate[world.ptype[here]] * sim.DT
            them += float((r * v / (tot + v)).sum()); everyone += float((r * (tot - 1 + v) / (tot + v)).sum())
        go = (day == sim.W).any(1) & commutes                               # shared rides, on days at work
        ti = transit[go]; tt = np.bincount(ti, minlength=world.n_places)[ti].astype(float); t_v = tv[go]
        r = rate[L.CAR] * cmin[go] / 1440.0
        them += float((r * t_v / (tt + t_v)).sum()); everyone += float((r * (tt - 1 + t_v) / (tt + t_v)).sum())
    return them / everyone
