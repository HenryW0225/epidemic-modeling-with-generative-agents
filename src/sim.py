"""The agent simulation.

Every agent follows their own LLM-written schedule (48 half-hour blocks) through
real places. Mixing is mean-field INSIDE each place: your risk is the infectiousness-
weighted share of the people who are there with you. Health state selects which of the
four generated schedules they use; the calendar selects which day type.

Disease stages map onto the four generated schedules:
    fine        susceptible, exposed, presymptomatic (infectious for ~2 days before
                symptoms, without knowing it), or infectious-but-asymptomatic
    mild        early symptomatic
    sick        peak symptomatic
    recovering  convalescent, still shedding a little
Children are less susceptible and more often asymptomatic (by age, Davies et al. 2020).

Every place has a type (home, care home, work, healthcare, school, shop, gathering,
church, car; see locations.py) and every type has its own risk: the transmission rate
per day together. The risk belongs to the place, not the activity: a cashier at work is
in a shop, a teacher at work is in a classroom, working from home is home.

The risks in results/risk_values.json are set so the model reproduces each kind of
place's measured secondary attack rate (calibrate_risk.py). One multiplier on all of
them, kappa, is fitted; the number infected at the start comes from the data.
"""
from dataclasses import dataclass, field
import datetime as dt, json
from pathlib import Path
import numpy as np
from county import RESULTS
from locations import SHOP, GATHER, CHURCH, CAR, PLACES

RISK_FILE = RESULTS / "risk_values.json"     # written by calibrate_risk.py

def load_schedules(path):
    """A generated schedule file. Refuses one that still lists unparsed people (their rows are
    all zeros, i.e. at home all day): run src/schedules/retry_bad.py on it first."""
    meta = json.loads(Path(str(path) + ".meta.json").read_text())
    n_bad = meta.get("n_bad", len(meta.get("bad", [])))
    if n_bad: raise SystemExit(f"{path}: {n_bad} people have no parsed schedule; run src/schedules/retry_bad.py first")
    s = np.load(path)
    if s.shape[1:] != (14, 48):                  # 14 days (src/schedules/generate.py DAYS) of 48 half-hour blocks
        raise SystemExit(f"{path}: layout {s.shape[1:]}, expected (14, 48)")
    s[s == WFH] = H                              # working from home is time at home
    return s

def risk_values():
    """Per-place risk, in the order of PLACES."""
    d = json.loads(RISK_FILE.read_text())
    return tuple(float(d[p]["rate"]) for p in PLACES)

S, E, P, IA, IM, IS, IR, R = range(8)       # P = presymptomatic, IA = asymptomatic
SCHED_OF_STATE = {S: 0, E: 0, P: 0, IA: 0, IM: 1, IS: 2, IR: 3}   # -> fine/mild/sick/recovering
H, W, SC, C, T, O, N, WFH = range(8)        # schedule letters (generate.LETTERS; WFH is its R, working from home,
                                            # which is home in the simulation); R above is the recovered state
BLOCKS = 48                                 # half-hour blocks
DT = 0.5 / 24.0                             # one block as a fraction of a day

# a churchgoer's Sunday outing with others that starts between 07:00 and 11:00 is church,
# for its whole length (a 10:00-11:30 service is church until 11:30). Thanksgiving uses the
# Sunday schedule, but there are no services: that morning's outing is a family gathering.
CHURCH_START, CHURCH_END = 14, 22
# other time with others is spent in groups of about 7 from the same neighbourhood:
# Thompson et al. 2021 report 6.4 close contacts per case at social gatherings
# (R_obs 0.38 / SAR 5.9%), i.e. the case plus about 6 others
GATHER_GROUP = 7
MAX_GROUPS = 64                                     # per neighbourhood at any one time
# in a shop and at church, the places of casual contact, a person's contacts are the people close to them, not
# everyone in the building: the measured 1.2% (Thompson et al. 2021) is the attack rate of casual CLOSE contacts
# (within about 6 feet for 15 minutes or more), and in half an hour in a shop or a pew that is about one other
# person. So each half hour the people in a shop or a congregation are paired, in an order drawn each day.
CASUAL_GROUP = 2
MAX_CASUAL = 1024                                   # pairs per shop or congregation at any one time (the largest shop peaks near 1,100 people)

# the 14 generated days of each person, in the order they are written (schedules/generate.py): their own healthy
# Monday to Sunday, a student's weekday without school, then a weekday and a weekend day for each of mild, sick and
# recovering
MON, TUE, WED, THU, FRI, SAT, SUN, NOSCHOOL = range(8)
SICK_DAYS = np.array([-1, 8, 10, 12])        # by schedule state (SCHED_OF_STATE): first of its weekday/weekend pair

# 2020 calendar. Schools meet in person on weekdays: most Michigan districts offered full-time
# in-person instruction that autumn (MSU EPIC, Nov 2020: 14% fully remote, mostly around Detroit
# and Lansing). Labor Day and Thanksgiving are holidays for everyone (their Sunday, without church);
# the days either side of Thanksgiving are school holidays. Under the Nov 18 order, high schools and
# colleges hold no in-person classes.
HOLIDAYS = {dt.date(2020, 9, 7), dt.date(2020, 11, 26)}           # Labor Day, Thanksgiving
SCHOOL_HOLIDAYS = {dt.date(2020, 11, 25), dt.date(2020, 11, 27)}

# by age 0-9, 10-19, ..., 70+ (Davies et al. 2020, Nat Med 26:1205): relative
# susceptibility to infection, and the share of infections that develop symptoms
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

# age-specific infection fatality rate (Levin et al. 2020)
def ifr_by_age(age):
    return np.clip(10 ** (-3.27 + 0.0524 * age) / 100.0, 0, 0.35)

def build_places(pop, loc, rng, n_neigh=200):
    """The place each person is in for each schedule letter, and each place's type."""
    n = len(pop["age"])
    hid = pop["hid"].astype(np.int64)
    g = np.zeros((n, 7), np.int64)
    g[:, H] = loc["home"]; g[:, N] = loc["home"]       # a care-home resident's home is the care home
    g[:, W] = np.where(loc["work"] >= 0, loc["work"], loc["home"])
    g[:, SC] = loc["school"]                           # own home if no classroom
    g[:, C] = loc["shop"]
    g[:, T] = np.where(loc["transit"] >= 0, loc["transit"], loc["home"])
    off = loc["n_places"]
    neigh = rng.integers(0, n_neigh, hid.max() + 1)[hid]      # households sit in a neighbourhood
    g[:, O] = off + neigh * MAX_GROUPS                  # gathering group is set block by block
    n_gather = n_neigh * MAX_GROUPS
    church = off + n_gather + neigh                     # one congregation per neighbourhood
    shops = np.flatnonzero(loc["place_type"] == SHOP)   # each shop's people are paired block by block (place_now)
    shop_index = np.full(off, -1, np.int64); shop_index[shops] = np.arange(len(shops))
    shop0 = off + n_gather + n_neigh; church0 = shop0 + len(shops) * MAX_CASUAL
    total = church0 + n_neigh * MAX_CASUAL
    ptype = np.concatenate([loc["place_type"], np.full(n_gather, GATHER, np.int8), np.full(n_neigh, CHURCH, np.int8),
                            np.full(len(shops) * MAX_CASUAL, SHOP, np.int8),
                            np.full(n_neigh * MAX_CASUAL, CHURCH, np.int8)]).astype(np.int64)
    return g, total, ptype, dict(church=church, neigh=neigh, gather0=off, shop_index=shop_index, shop0=shop0,
                                 church0=church0)

def _pairs(idx, unit, key, base):
    """Place ids for people idx in units (a shop, a congregation): within each unit, in the order of the day's key,
    consecutive groups of CASUAL_GROUP."""
    order = np.lexsort((key[idx], unit))
    u_s = unit[order]
    rank = np.arange(idx.size) - np.searchsorted(u_s, u_s)
    out = np.empty(idx.size, np.int64)
    out[order] = base + u_s * MAX_CASUAL + np.minimum(rank // CASUAL_GROUP, MAX_CASUAL - 1)
    return out

def church_blocks(day, at_church):
    """(n, 48) True where a person is at church: churchgoers on a Sunday-type day, in any
    stretch out with others that begins between CHURCH_START and CHURCH_END."""
    out = day == O
    start = out & ~np.concatenate([np.zeros((len(out), 1), bool), out[:, :-1]], 1)
    began = np.maximum.accumulate(np.where(start, np.arange(out.shape[1]), -1), axis=1)
    return out & at_church[:, None] & (began >= CHURCH_START) & (began < CHURCH_END)

def place_now(glob, places, letters, b, in_church, key):
    """Where each person is in block b, given their schedule letters for it.
    in_church: who is at church in this block (church_blocks); key: a random number per
    person for the day, so gathering groups hold together."""
    here = glob[np.arange(len(letters)), letters]
    out = letters == O
    m = in_church & out; out = out & ~m
    pc = np.flatnonzero(m)                              # at church: paired within the neighbourhood's congregation
    if pc.size: here[pc] = _pairs(pc, places["neigh"][pc], key, places["church0"])
    inside = here < len(places["shop_index"])           # at a shop, as a customer or on staff: paired in that shop
    ps = np.flatnonzero(inside & (places["shop_index"][np.where(inside, here, 0)] >= 0))
    if ps.size: here[ps] = _pairs(ps, places["shop_index"][here[ps]], key, places["shop0"])
    idx = np.flatnonzero(out)
    if idx.size:
        nb = places["neigh"][idx]
        order = np.lexsort((key[idx], nb))              # by neighbourhood, then the day's key
        nb_s = nb[order]
        rank = np.arange(idx.size) - np.searchsorted(nb_s, nb_s)
        grp = np.minimum(rank // GATHER_GROUP, MAX_GROUPS - 1)
        here[idx[order]] = places["gather0"] + nb_s * MAX_GROUPS + grp
    return here

def day_slots(date, student, remote=None):
    """The healthy day each person lives on this date: their own Monday to Sunday; a student's weekday without school
    on school holidays and, under the order, for remote students (remote: high schools and colleges); on Labor Day
    and Thanksgiving their Sunday, without church. Returns (each person's day, weekend or holiday?, church?)."""
    n = len(student)
    if date in HOLIDAYS: return np.full(n, SUN), True, False
    wd = date.weekday()                                 # Monday = 0
    out = np.full(n, wd)
    if wd < 5:
        if date in SCHOOL_HOLIDAYS: out[student] = NOSCHOOL
        elif remote is not None: out[student & remote] = NOSCHOOL
    return out, wd >= 5, wd == 6

def slot_of(healthy, sched_state, weekend):
    """The day each person follows: their healthy day, or their weekday or weekend day of their health state."""
    return np.where(sched_state == 0, healthy, SICK_DAYS[sched_state] + int(weekend))

def day_letters(sched, rows, healthy, sched_state, weekend):
    """The letters each person in rows lives today: the day of their health state (slot_of). On a day without school
    for them (a school holiday, or remote classes under the order) there is no school when they are unwell either:
    the unwell weekdays were written for ordinary school days."""
    day = sched[rows, slot_of(healthy, sched_state, weekend)]
    closed = healthy == NOSCHOOL
    return np.where(closed[:, None] & (day == SC), H, day) if closed.any() else day

def order_remote(pop):
    """Students whose classes go remote under the Nov 18 order: grades 9-12 and college
    (ACS grade codes 11-16)."""
    return np.asarray(pop["student"], bool) & (np.asarray(pop["grade"]) >= 11)

def stage_days(mean):
    """Average length of a stage as the simulation runs it. A stage's length is drawn from an exponential with this
    mean, but people move between stages once a day, at the end of the first day the draw has run out: a whole
    number of days, on average 1 / (1 - exp(-1/mean)), about half a day more than the mean. (The latent stage
    starts on the day of infection, which counts as half a day, so it averages about its mean.)"""
    return 1.0 / (1.0 - np.exp(-1.0 / mean))

def mean_infectious_days(age, dz):
    """Average infectious time per infection for these residents, as the simulation runs it: each stage's length
    (stage_days) times how infectious it is, on the symptomatic and asymptomatic tracks, weighted by the share
    symptomatic. The SEIR model uses this as its infectious period, so both models have the same disease."""
    L = stage_days
    sym = L(dz.presymp) * dz.shed_presymp + L(dz.mild) * dz.shed_mild + L(dz.sick) * dz.shed_sick + L(dz.recover) * dz.shed_recover
    p = float(by_age(CLINICAL, age).mean())
    return p * sym + (1 - p) * L(dz.asymp_days) * dz.shed_asymp

def seed_states(dz, rng, ages):
    """Spread the initial infections across stages in proportion to how long each
    stage lasts on that person's track (symptomatic or not), so the run does not
    start with a synchronised pulse."""
    k = len(ages); sym = rng.random(k) < by_age(CLINICAL, ages)
    tracks = {True: (np.array([E, P, IM, IS, IR]), np.array([dz.latent, dz.presymp, dz.mild, dz.sick, dz.recover])),
              False: (np.array([E, IA]), np.array([dz.latent, dz.asymp_days]))}
    st = np.zeros(k, np.int8); tm = np.zeros(k)
    for flag, (states, dur) in tracks.items():
        m = np.flatnonzero(sym == flag)
        pick = rng.choice(len(states), size=m.size, p=dur / dur.sum())
        st[m] = states[pick]; tm[m] = rng.uniform(0, 1, m.size) * dur[pick]
    return st, tm

def simulate(pop, loc, sched, dz: Disease, start, days, rng=None, record_where=True,
             sched_after=None, switch_day=None):
    """sched is (n, 14 days, 48 blocks), the days of src/schedules/generate.py DAYS.

    sched_after / switch_day: from switch_day onward everyone follows the schedules
    generated under the new government rules. Nothing else changes.
    record_where: also record the kind of place of each infection. It draws from its own random
    stream, so recording never changes a run: the same seed gives the same epidemic either way."""
    rng = np.random.default_rng() if rng is None else rng
    rng_where = np.random.default_rng(int(rng.integers(2 ** 62)))   # drawn whether or not we record
    n = len(pop["age"]); age = pop["age"].astype(int)
    student = np.asarray(pop["student"], bool)
    remote = order_remote(pop)
    glob, n_loc, ptype, places = build_places(pop, loc, rng)
    churchgoer = np.asarray(pop["church"], bool)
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
    infected_day = np.full(n, -1, np.int32)
    infected_where = np.full(n, -1, np.int8)      # type of place each person was infected in
    daily_inf = np.zeros(days); daily_death = np.zeros(days)
    where = np.zeros(NP)
    ifr = ifr_by_age(age)

    shed_of = np.zeros(8); shed_of[P] = dz.shed_presymp; shed_of[IA] = dz.shed_asymp
    shed_of[IM] = dz.shed_mild; shed_of[IS] = dz.shed_sick; shed_of[IR] = dz.shed_recover
    sched_idx = np.zeros(8, np.int8)
    for st_, si in SCHED_OF_STATE.items(): sched_idx[st_] = si
    rows = np.arange(n)
    commute_min = loc["transit_min"]; veh = loc["vehicle"]
    commutes = (veh > 1) & (commute_min > 0)

    for t in range(days):
        date = start + dt.timedelta(days=t)
        after = sched_after is not None and switch_day is not None and t >= switch_day
        healthy, weekend, sunday = day_slots(date, student, remote if after else None)
        shed = shed_of[state]
        # transmission only happens if someone is infectious, but the disease must
        # still progress every day either way
        if shed.any():
            day = day_letters(sched_after if after else sched, rows, healthy, sched_idx[state], weekend)   # (n, 48)
            foi = np.zeros(n); foi_by = np.zeros((n, NP)) if record_where else None
            cb = church_blocks(day, churchgoer & sunday)
            key = rng.random(n)
            for b in range(BLOCKS):
                here = place_now(glob, places, day[:, b].astype(np.int64), b, cb[:, b], key)
                typ = ptype[here]
                inf = np.bincount(here, shed, n_loc)
                tot = np.bincount(here, minlength=n_loc)
                f = rate[typ] * inf[here] / np.maximum(tot[here], 1.0) * DT
                foi += f
                if record_where: foi_by[rows, typ] += f
            # commuting: only people who share a vehicle, only on days they go to work
            at_work = (day == W).any(1) & commutes
            if at_work.any():
                hid_t = glob[:, T]
                inf = np.bincount(hid_t[at_work], shed[at_work], n_loc)
                tot = np.bincount(hid_t[at_work], minlength=n_loc)
                f = np.zeros(n)
                f[at_work] = (rate[CAR] * inf[hid_t[at_work]] /
                              np.maximum(tot[hid_t[at_work]], 1.0) * (commute_min[at_work] / 1440.0))
                foi += f
                if record_where: foi_by[:, CAR] += f

            hit = np.flatnonzero((state == S) & (rng.random(n) < -np.expm1(-foi * susc)))
            if hit.size:
                if record_where:
                    wgt = foi_by[hit]; wgt = wgt / np.maximum(wgt.sum(1, keepdims=True), 1e-12)
                    pick = (wgt.cumsum(1) > rng_where.random(hit.size)[:, None]).argmax(1)
                    np.add.at(where, pick, 1)
                    infected_where[hit] = pick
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
