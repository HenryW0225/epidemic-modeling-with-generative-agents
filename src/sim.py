"""The agent simulation.

Every resident follows their own LLM-written schedule (48 half-hour blocks) through real places (locations.py). Mixing
is mean-field INSIDE each place: your risk is the infectiousness-weighted share of the people there with you, times
the place's risk and the time. Health state selects which of the generated days they live; the calendar selects which
day of the week.

Disease stages map onto the generated days:
    fine        susceptible, exposed, presymptomatic (infectious for ~2 days before symptoms, without knowing it), or
                infectious-but-asymptomatic
    mild        early symptomatic
    sick        peak symptomatic
    recovering  convalescent, still shedding a little
Children are less susceptible and more often asymptomatic (by age, Davies et al. 2020).

Where people are in each half hour, by the letter of their schedule (generate.LETTERS):
    H, R, N     home (R: working from home; N: inside the care facility where they live); a household with visitors is
                at its visit (a gathering) while they are there
    W           their work place (locations.py); store, restaurant and recreation staff are among the people of their venue
    S           their classroom
    C, F, E     the store, restaurant or recreation place their household picked for the day (Huff); the people there
                are split, in an order drawn each day, into pairs: at a public place a casual close contact is the one
                person you are near (Thompson et al. 2021). Restaurants too (changed on 2026-11-18 from groups of 7
                with the social-gathering rate: drawn anew every half hour, they gave a diner about 24 contacts a visit
                and a server about 96 a shift, and half of all infections)
    M           a staff team of the clinic their household goes to that day
    V           the home of the household of their social group they visit that day: preferably one with someone home
    G           their social group's gathering
    P           their congregation, in pairs
Every place type has its own risk, the transmission rate per day together (results/risk_values.json, set by
calibrate_risk.py from each kind of place's measured secondary attack rate); one multiplier on all of them, kappa, is
fitted. People we do not simulate (locations.py) are as infectious as the county's workers at work (coworkers, staff,
riders) or students at school (classmates) at that time.
"""
from dataclasses import dataclass, field
import datetime as dt, json
from pathlib import Path
import numpy as np
from county import RESULTS, DRAW
import locations as L
import season

RISK_FILE = RESULTS / ("risk_values.json" if DRAW == 1 else f"risk_values_d{DRAW}.json")   # written by calibrate_risk.py
PLACES = L.PLACES

def load_schedules(path):
    """A generated schedule file. Refuses one that still lists unparsed people (their rows are all zeros, i.e. at home
    all day)."""
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    if meta.get("n_bad", len(meta.get("bad", []))):
        raise SystemExit(f"{path}: {meta['n_bad']} people have no parsed schedule")
    s = np.load(path)
    if s.shape[1:] != (15, 48):                  # 15 days (src/schedules/generate.py DAYS) of 48 half-hour blocks
        raise SystemExit(f"{path}: layout {s.shape[1:]}, expected (15, 48)")
    return s

def risk_values():
    """Per-place risk, in the order of PLACES."""
    d = json.loads(RISK_FILE.read_text())
    return tuple(float(d[p]["rate"]) for p in PLACES)

S, E, P, IA, IM, IS, IR, R = range(8)       # P = presymptomatic, IA = asymptomatic
SCHED_OF_STATE = {S: 0, E: 0, P: 0, IA: 0, IM: 1, IS: 2, IR: 3}   # -> fine/mild/sick/recovering
H, W, RH, SC, C, M, F, V, G, PR, EX, N = range(12)   # schedule letters (generate.LETTERS); RH: working from home
BLOCKS = 48                                 # half-hour blocks
DT = 0.5 / 24.0                             # one block as a fraction of a day
CASUAL_GROUP = 2                            # people per group at a store, restaurant, recreation place or church
CAP = {L.STORE: 1024, L.REC: 1024, L.CHURCH: 1024, L.FOOD: 1024}    # groups per place at any one time (more than enough)

# the 15 generated days, in the order they are written (schedules/generate.py)
MON, TUE, WED, THU, FRI, SAT, SUN, THANKS, NOSCHOOL = range(9)
SICK_DAYS = np.array([-1, 9, 11, 13])        # by schedule state (SCHED_OF_STATE): first of its weekday/weekend pair

# 2020 calendar. Schools meet in person on weekdays: most Michigan districts offered full-time in-person instruction
# that autumn (MSU EPIC, Nov 2020: 14% fully remote, mostly around Detroit and Lansing). Thanksgiving is its own
# generated day; Labor Day (a holiday from school and most work) is lived as the person's Saturday; the days either
# side of Thanksgiving are school holidays. Under the Nov 18 order, high schools and colleges hold no in-person classes.
THANKSGIVING = dt.date(2020, 11, 26)
LABOR_DAY = dt.date(2020, 9, 7)
SCHOOL_HOLIDAYS = {dt.date(2020, 11, 25), dt.date(2020, 11, 27)}

# by age 0-9, 10-19, ..., 70+ (Davies et al. 2020, Nat Med 26:1205): relative susceptibility to infection, and the
# share of infections that develop symptoms
SUSCEPTIBILITY = (0.40, 0.38, 0.79, 0.86, 0.80, 0.82, 0.88, 0.74)
CLINICAL = (0.29, 0.21, 0.27, 0.33, 0.40, 0.49, 0.63, 0.69)

def by_age(values, age):
    return np.asarray(values, float)[np.minimum(np.asarray(age, int) // 10, len(values) - 1)]

@dataclass
class Disease:
    latent: float = 3.0            # days exposed before infectious
    presymp: float = 2.0           # infectious before symptoms (incubation 3 + 2 = 5 days, Lauer et al. 2020)
    mild: float = 2.0              # early symptomatic
    sick: float = 4.0              # peak symptomatic
    recover: float = 4.0           # convalescent
    asymp_days: float = 6.0
    shed_presymp: float = 1.0
    shed_asymp: float = 0.5
    shed_mild: float = 1.0
    shed_sick: float = 1.0
    shed_recover: float = 0.3
    death_delay: float = 10.0
    kappa: float = 1.0             # one multiplier on every place's risk (fitted)
    risk: tuple = field(default_factory=risk_values)   # per day together, by place type
    seeds: int = 200               # people infected at the start (run_experiment.py sets it from the data)
    seed_ages: tuple = None        # (lo, hi): place the starting infections in this age range only
    initial_immune: float = 0.07   # infected before the window (from data)

def ifr_by_age(age):
    """Age-specific infection fatality rate (Levin et al. 2020)."""
    return np.clip(10 ** (-3.27 + 0.0524 * age) / 100.0, 0, 0.35)

# ---------------------------------------------------------------- where people are
class World:
    """One run's places (locations.assign) and the place ids of the groups formed in venues every half hour."""
    def __init__(self, pop, rng):
        loc = L.assign(pop, rng)
        self.loc = loc; self.n = len(pop["age"]); n0 = loc["n_places"]
        self.hh = loc["hh"]
        self.pool = {}                                   # place type -> (first id, number of venues)
        v = loc["venues"]; nxt = n0
        for typ, count in ((L.STORE, len(v["store"]["blocks"])), (L.FOOD, len(v["restaurant"]["blocks"])),
                           (L.REC, len(v["recreation"]["blocks"])), (L.CHURCH, loc["n_congregations"])):
            self.pool[typ] = (nxt, count); nxt += count * CAP[typ]
        self.n_places = nxt
        types = [loc["place_type"]] + [np.full(c * CAP[t], t, np.int8) for t, (_, c) in self.pool.items()]
        self.ptype = np.concatenate(types).astype(np.int64)
        self.virt = np.concatenate([loc["virt"], np.zeros(nxt - n0)])
        self.vkind = np.concatenate([loc["vkind"], np.zeros(nxt - n0, np.int8)])
        # a venue's staff: which pool (type, venue)
        so = loc["staff_of"]; self.staff_type = np.full(self.n, -1); self.staff_venue = np.full(self.n, -1)
        for kind, typ in (("store", L.STORE), ("restaurant", L.FOOD), ("recreation", L.REC)):
            m = (so >= L.PLACE_POOL[kind]) & (so < L.PLACE_POOL[kind] + 1_000_000)
            self.staff_type[m] = typ; self.staff_venue[m] = so[m] - L.PLACE_POOL[kind]
        med = v["medical"]; k = max(len(t) for t in med["teams"])
        self.med_teams = np.full((len(med["teams"]), k), -1, np.int64); self.med_n = np.zeros(len(med["teams"]), np.int64)
        for j, t in enumerate(med["teams"]): self.med_teams[j, :len(t)] = t; self.med_n[j] = len(t)
        self.cdf = {kind: v[kind]["cdf"] for kind in ("store", "restaurant", "recreation", "medical")}

    def day(self, letters, rng):
        """The day's choices: a random order for the groups in venues, each household's store, restaurant, recreation
        place and clinic, each patient's team, and each visiting household's host."""
        loc, hh = self.loc, self.hh
        ctx = dict(key=rng.random(self.n))
        for kind in self.cdf:
            u = rng.random(loc["n_hh"]).astype(np.float32)[:, None]
            ctx[kind] = np.minimum((self.cdf[kind] < u).sum(1), self.cdf[kind].shape[1] - 1)
        mv = ctx["medical"][hh]
        ctx["med_team"] = self.med_teams[mv, (rng.random(self.n) * self.med_n[mv]).astype(np.int64)]
        # visits: each visiting household goes to one household of its group, preferably one with someone at home when
        # the visit starts (households with no one home get a small weight, so a visit always has a host)
        host = np.full(loc["n_hh"], -1, np.int64)
        vis = letters == V
        if vis.any():
            first = np.where(vis.any(1), vis.argmax(1), BLOCKS)
            f_hh = np.full(loc["n_hh"], BLOCKS); np.minimum.at(f_hh, hh, first)
            visiting = np.flatnonzero((f_hh < BLOCKS) & (loc["group"] >= 0))
            if visiting.size:
                athome = np.zeros((loc["n_hh"], BLOCKS), np.int32)
                r, b = np.nonzero(np.isin(letters, (H, RH)))
                np.add.at(athome, (hh[r], b), 1)
                cand = loc["group_hh"][loc["group"][visiting]]                    # (k, width), -1 padded
                ok = (cand >= 0) & (cand != visiting[:, None])
                w = np.where(ok, athome[np.maximum(cand, 0), f_hh[visiting][:, None]] + 0.01, 0.0)
                has = w.sum(1) > 0
                cw = np.cumsum(w[has], 1); u = rng.random(int(has.sum()))[:, None] * cw[:, -1:]
                pick = (cw < u).sum(1)
                host[visiting[has]] = cand[has][np.arange(int(has.sum())), pick]
        ctx["host"] = host
        return ctx

    def place_now(self, letters, ctx):
        """Where each person is in one half hour, given their letters for it."""
        loc, hh, n = self.loc, self.hh, self.n
        here = loc["home"].copy()                                     # H, R, N and anything without a place: home
        m = letters == W; here[m] = loc["work"][m]
        m = (letters == SC) & (loc["school"] >= 0); here[m] = loc["school"][m]
        m = letters == M; here[m] = ctx["med_team"][m]
        m = (letters == G) & (loc["group"][hh] >= 0); here[m] = loc["gather"][loc["group"][hh[m]]]
        vis = (letters == V) & (ctx["host"][hh] >= 0)
        here[vis] = loc["visit"][ctx["host"][hh[vis]]]
        if vis.any():                                                 # the hosts at home are at the visit
            hosting = np.zeros(loc["n_hh"], bool); hosting[ctx["host"][hh[vis]]] = True
            m = np.isin(letters, (H, RH)) & hosting[hh]; here[m] = loc["visit"][hh[m]]
        m = (letters == V) & ~vis & (loc["group"][hh] >= 0)          # no household to visit: the group's gathering
        here[m] = loc["gather"][loc["group"][hh[m]]]
        # venues: customers and staff on shift, split into pairs or groups in the day's order
        unit = np.full(n, -1, np.int64); typ = np.full(n, -1, np.int64)
        for letter, kind, t in ((C, "store", L.STORE), (F, "restaurant", L.FOOD), (EX, "recreation", L.REC)):
            m = letters == letter; unit[m] = ctx[kind][hh[m]]; typ[m] = t
        m = (letters == PR) & (loc["congregation"][hh] >= 0); unit[m] = loc["congregation"][hh[m]]; typ[m] = L.CHURCH
        m = (letters == W) & (self.staff_type >= 0); unit[m] = self.staff_venue[m]; typ[m] = self.staff_type[m]
        for t, (base, _) in self.pool.items():
            idx = np.flatnonzero(typ == t)
            if not idx.size: continue
            size = CASUAL_GROUP
            u = unit[idx]; order = np.lexsort((ctx["key"][idx], u)); u_s = u[order]
            rank = np.arange(idx.size) - np.searchsorted(u_s, u_s)
            here[idx[order]] = base + u_s * CAP[t] + np.minimum(rank // size, CAP[t] - 1)
        return here

    def foi(self, here, shed, letters, outside=None):
        """Each person's exposure in this half hour, before the place's risk: the infectiousness-weighted share of the
        people there, counting the people we do not simulate as infectious as the county's workers at work or students
        at school at this time, or as given (outside: (at work, at school), the check in outside.py)."""
        inf = np.bincount(here, shed, self.n_places); tot = np.bincount(here, minlength=self.n_places).astype(float)
        if outside is None:
            w, s = letters == W, letters == SC
            sw = shed[w].mean() if w.any() else 0.0; ss = shed[s].mean() if s.any() else 0.0
        else:
            sw, ss = outside
        v = self.virt * (tot > 0)
        inf = inf + v * np.where(self.vkind == L.VIRT_WORKER, sw, np.where(self.vkind == L.VIRT_STUDENT, ss, 0.0))
        return inf[here] / np.maximum(tot + v, 1.0)[here]

# ---------------------------------------------------------------- calendar and health
def day_slots(date, student, remote=None):
    """The healthy day each person lives on this date: their own Monday to Sunday; Thanksgiving; on Labor Day their
    Saturday; a student's weekday without school on school holidays and, under the order, for remote students (high
    schools and colleges). Returns (each person's day, a weekend or holiday?)."""
    n = len(student)
    if date == THANKSGIVING: return np.full(n, THANKS), True
    if date == LABOR_DAY: return np.full(n, SAT), True
    wd = date.weekday()                                 # Monday = 0
    out = np.full(n, wd)
    if wd < 5:
        if date in SCHOOL_HOLIDAYS: out[student] = NOSCHOOL
        elif remote is not None: out[student & remote] = NOSCHOOL
    return out, wd >= 5

def slot_of(healthy, sched_state, weekend):
    """The day each person follows: their healthy day, or their weekday or weekend day of their health state."""
    return np.where(sched_state == 0, healthy, SICK_DAYS[sched_state] + int(weekend))

def day_letters(sched, rows, healthy, sched_state, weekend):
    """The letters each person in rows lives today: the day of their health state (slot_of). On a day without school
    for them (a school holiday, or remote classes under the order) there is no school when they are unwell either: the
    unwell weekdays were written for ordinary school days."""
    day = sched[rows, slot_of(healthy, sched_state, weekend)]
    closed = healthy == NOSCHOOL
    return np.where(closed[:, None] & (day == SC), H, day) if closed.any() else day

def order_remote(pop):
    """Students whose classes go remote under the Nov 18 order: grades 9-12 and college (ACS grade codes 11-16)."""
    return np.asarray(pop["student"], bool) & (np.asarray(pop["grade"]) >= 11)

def stage_days(mean):
    """Average length of a stage as the simulation runs it. A stage's length is drawn from an exponential with this
    mean, but people move between stages once a day, at the end of the first day the draw has run out: a whole number
    of days, on average 1 / (1 - exp(-1/mean)), about half a day more than the mean."""
    return 1.0 / (1.0 - np.exp(-1.0 / mean))

def mean_infectious_days(age, dz):
    """Average infectious time per infection for these residents, as the simulation runs it: each stage's length times
    how infectious it is, on the symptomatic and asymptomatic tracks, weighted by the share symptomatic. The SEIR
    model uses this as its infectious period, so both models have the same disease."""
    Ls = stage_days
    sym = Ls(dz.presymp) * dz.shed_presymp + Ls(dz.mild) * dz.shed_mild + Ls(dz.sick) * dz.shed_sick + Ls(dz.recover) * dz.shed_recover
    p = float(by_age(CLINICAL, age).mean())
    return p * sym + (1 - p) * Ls(dz.asymp_days) * dz.shed_asymp

def seed_states(dz, rng, ages):
    """Spread the initial infections across stages in proportion to how long each stage lasts on that person's track
    (symptomatic or not), so the run does not start with a synchronised pulse."""
    k = len(ages); sym = rng.random(k) < by_age(CLINICAL, ages)
    tracks = {True: (np.array([E, P, IM, IS, IR]), np.array([dz.latent, dz.presymp, dz.mild, dz.sick, dz.recover])),
              False: (np.array([E, IA]), np.array([dz.latent, dz.asymp_days]))}
    st = np.zeros(k, np.int8); tm = np.zeros(k)
    for flag, (states, dur) in tracks.items():
        m = np.flatnonzero(sym == flag)
        pick = rng.choice(len(states), size=m.size, p=dur / dur.sum())
        st[m] = states[pick]; tm[m] = rng.uniform(0, 1, m.size) * dur[pick]
    return st, tm

def simulate(pop, sched, dz: Disease, start, days, rng=None, record_where=True, sched_after=None, switch_day=None,
             world=None, outside=None):
    """sched is (n, 15 days, 48 blocks), the days of src/schedules/generate.py DAYS.

    sched_after / switch_day: from switch_day onward everyone follows the schedules generated under the new rules.
    world: the run's places (World); drawn from rng when not given, so a run's places are part of its seed.
    record_where: also record the kind of place of each infection, from its own random stream (recording never changes
    a run).
    outside: the check in outside.py: how infectious the people we do not simulate are each day (outside.series: arrays
    "work" and "school", one value a day); None: as the county's own workers and students (the main run)."""
    rng = np.random.default_rng() if rng is None else rng
    rng_where = np.random.default_rng(int(rng.integers(2 ** 62)))   # drawn whether or not we record
    world = world or World(pop, np.random.default_rng(int(rng.integers(2 ** 62))))
    n = len(pop["age"]); age = pop["age"].astype(int)
    student = np.asarray(pop["student"], bool)
    remote = order_remote(pop)
    rate = dz.kappa * np.asarray(dz.risk, float)        # by place type
    NP = len(PLACES)
    susc = by_age(SUSCEPTIBILITY, age); clin = by_age(CLINICAL, age)

    state = np.zeros(n, np.int8); timer = np.zeros(n)
    if dz.initial_immune > 0:                           # infected before the window opens
        state[rng.choice(n, int(dz.initial_immune * n), replace=False)] = R
    pool = np.flatnonzero(state == S)                  # the starting infections: random residents
    if dz.seed_ages is not None:
        pool = pool[(age[pool] >= dz.seed_ages[0]) & (age[pool] <= dz.seed_ages[1])]
    idx = rng.choice(pool, dz.seeds, replace=False)
    state[idx], timer[idx] = seed_states(dz, rng, age[idx])
    will_die = np.zeros(n, bool); die_day = np.full(n, -1, np.int32)
    sym0 = np.isin(state, [P, IM, IS, IR])                # IFR applies to symptomatic infections
    will_die[sym0] = rng.random(sym0.sum()) < (ifr_by_age(age[sym0]) / clin[sym0])
    infected_day = np.full(n, -1, np.int32); infected_where = np.full(n, -1, np.int8)
    daily_inf = np.zeros(days); daily_death = np.zeros(days); where = np.zeros(NP)
    ifr = ifr_by_age(age)

    shed_of = np.zeros(8); shed_of[P] = dz.shed_presymp; shed_of[IA] = dz.shed_asymp
    shed_of[IM] = dz.shed_mild; shed_of[IS] = dz.shed_sick; shed_of[IR] = dz.shed_recover
    sched_idx = np.zeros(8, np.int8)
    for st_, si in SCHED_OF_STATE.items(): sched_idx[st_] = si
    rows = np.arange(n)
    transit, commute_min = world.loc["transit"], world.loc["transit_min"]
    commutes = (transit >= 0) & (commute_min > 0)
    tv = world.virt[np.maximum(transit, 0)] * commutes

    for t in range(days):
        date = start + dt.timedelta(days=t)
        s_day = season.factor(date)                      # the season's effect on every contact that day (season.py)
        after = sched_after is not None and switch_day is not None and t >= switch_day
        healthy, weekend = day_slots(date, student, remote if after else None)
        shed = shed_of[state]
        day = day_letters(sched_after if after else sched, rows, healthy, sched_idx[state], weekend)   # (n, 48)
        ctx = world.day(day, rng)                       # drawn every day, so a run does not depend on who is infectious
        out_t = None if outside is None else (outside["work"][t], outside["school"][t])
        if shed.any() or outside is not None:
            foi = np.zeros(n); foi_by = np.zeros((n, NP)) if record_where else None
            for b in range(BLOCKS):
                lt = day[:, b].astype(np.int64)
                here = world.place_now(lt, ctx)
                f = rate[world.ptype[here]] * world.foi(here, shed, lt, out_t) * DT
                foi += f
                if record_where: foi_by[rows, world.ptype[here]] += f
            # commuting: only people who share a vehicle, only on days they go to work
            at_work = (day == W).any(1) & commutes
            if at_work.any():
                ti = transit[at_work]
                inf = np.bincount(ti, shed[at_work], world.n_places); tot = np.bincount(ti, minlength=world.n_places)
                sw = shed[at_work].mean() if outside is None else out_t[0]
                f = np.zeros(n)
                f[at_work] = rate[L.CAR] * (inf[ti] + tv[at_work] * sw) / np.maximum(tot[ti] + tv[at_work], 1.0) \
                             * (commute_min[at_work] / 1440.0)
                foi += f
                if record_where: foi_by[:, L.CAR] += f

            hit = np.flatnonzero((state == S) & (rng.random(n) < -np.expm1(-foi * s_day * susc)))
            if hit.size:
                if record_where:
                    wgt = foi_by[hit]; wgt = wgt / np.maximum(wgt.sum(1, keepdims=True), 1e-12)
                    pick = (wgt.cumsum(1) > rng_where.random(hit.size)[:, None]).argmax(1)
                    np.add.at(where, pick, 1); infected_where[hit] = pick
                state[hit] = E; timer[hit] = rng.exponential(dz.latent, hit.size)
                infected_day[hit] = t; daily_inf[t] = hit.size

        timer -= 1.0
        was = state.copy(); due = timer <= 0
        m = np.flatnonzero(due & (was == E))
        if m.size:
            sym = rng.random(m.size) < clin[m]
            a = m[~sym]; state[a] = IA; timer[a] = rng.exponential(dz.asymp_days, a.size)
            b_ = m[sym]; state[b_] = P; timer[b_] = rng.exponential(dz.presymp, b_.size)
            d = b_[rng.random(b_.size) < (ifr[b_] / clin[b_])]
            will_die[d] = True
        m = np.flatnonzero(due & (was == P)); state[m] = IM; timer[m] = rng.exponential(dz.mild, m.size)
        m = np.flatnonzero(due & (was == IM)); state[m] = IS; timer[m] = rng.exponential(dz.sick, m.size)
        m = np.flatnonzero(due & (was == IS))
        if m.size:
            state[m] = IR; timer[m] = rng.exponential(dz.recover, m.size)
            d = m[will_die[m]]; die_day[d] = t + int(dz.death_delay)
        m = np.flatnonzero(due & np.isin(was, [IA, IR])); state[m] = R
        daily_death[t] = int((die_day == t).sum())

    ever = (state != S) & (infected_day >= 0)      # infections inside the window only
    return dict(daily_infections=daily_inf, daily_deaths=daily_death, infected_where=infected_where,
                attack=float(ever.mean()), infected_day=infected_day,
                where=where / max(where.sum(), 1), n=n,
                attack_by_age=np.array([ever[(age >= lo) & (age <= hi)].mean()
                                        for lo, hi in ((0,17),(18,44),(45,64),(65,74),(75,120))]))
