"""
Schedule-driven agent-based epidemic model.

Architecture follows the grant proposal's Workflow figure:

    agent state  ->  daily schedule (48 x 30-min slots)  ->  co-location
                 ->  exposure  ->  disease progression  ->  next day

The only departure is where schedules come from. Instead of one live LLM call
per agent per day, schedules are drawn from an offline bank of LLM-authored
day plans indexed by (role, observable health, perceived prevalence). This is
the "decision bank" / "policy compilation" strategy used by arXiv 2606.06360
and GenWorld (arXiv 2606.27650), and is what the proposal's Problem 2 calls a
surrogate. See data/schedule_bank.json.

The three Scenario 1 feedback conditions are implemented as restrictions on
which parts of the lookup key an agent is permitted to read. That is the whole
difference between them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SLOTS_PER_DAY = 48
SLOT_HOURS = 0.5

DATA = Path(__file__).resolve().parent.parent / "data"

# Location types and their relative per-slot transmission risk.
# BAKERY = 0.11 is the value given in the proposal's worked example.
LOC_TYPES = [
    "HOME", "WORK", "SCHOOL", "MARKET", "BAKERY",
    "CHURCH", "CLINIC", "OUTDOORS", "FRIEND_HOME",
]
LOC_BETA = np.array([0.15, 0.08, 0.12, 0.10, 0.11, 0.13, 0.18, 0.02, 0.14])
LOC_IDX = {name: i for i, name in enumerate(LOC_TYPES)}

# Location types shut by a mandatory lockdown.
LOCKDOWN_CLOSES = ["SCHOOL", "MARKET", "BAKERY", "CHURCH", "FRIEND_HOME"]

ROLES = ["child", "essential_worker", "office_worker", "shopkeeper", "retiree"]
ROLE_IDX = {r: i for i, r in enumerate(ROLES)}
ROLE_SHARE = np.array([0.18, 0.20, 0.30, 0.07, 0.25])

# Roles whose workplace stays open through a lockdown.
ESSENTIAL_ROLES = {"essential_worker"}

HEALTH_LEVELS = ["well", "mild", "ill"]
HEALTH_IDX = {h: i for i, h in enumerate(HEALTH_LEVELS)}
PREV_LEVELS = ["low", "moderate", "high"]
PREV_IDX = {p: i for i, p in enumerate(PREV_LEVELS)}

# Disease compartments.
S, E, IP, IA, IS, R = range(6)
INFECTIOUS = (IP, IA, IS)


# ---------------------------------------------------------------------------
# Schedule bank
# ---------------------------------------------------------------------------


def _hhmm_to_slot(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 2 + (1 if int(m) >= 30 else 0)


def load_bank(path: Path | None = None):
    """Expand the LLM-authored block schedules into per-slot arrays.

    Returns (loc, disc) each of shape (role, health, prevalence, 48):
      loc[...]  location-type index occupied in that slot
      disc[...] whether that slot is discretionary (droppable under distancing)
    """
    path = path or (DATA / "schedule_bank.json")
    bank = json.loads(path.read_text())

    shape = (len(ROLES), len(HEALTH_LEVELS), len(PREV_LEVELS), SLOTS_PER_DAY)
    loc = np.full(shape, LOC_IDX["HOME"], dtype=np.int8)
    disc = np.zeros(shape, dtype=bool)
    seen = set()

    for e in bank["entries"]:
        r, h, p = ROLE_IDX[e["role"]], HEALTH_IDX[e["health"]], PREV_IDX[e["prevalence"]]
        seen.add((r, h, p))
        for b in e["blocks"]:
            a = _hhmm_to_slot(b["start"])
            z = SLOTS_PER_DAY if b["end"] == "24:00" else _hhmm_to_slot(b["end"])
            loc[r, h, p, a:z] = LOC_IDX[b["loc"]]
            disc[r, h, p, a:z] = bool(b.get("disc", False))

    missing = {(r, h, p) for r in range(len(ROLES))
               for h in range(len(HEALTH_LEVELS))
               for p in range(len(PREV_LEVELS))} - seen
    if missing:
        raise ValueError(f"schedule bank is missing {len(missing)} state(s): {sorted(missing)[:5]}")
    return loc, disc


# ---------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------


@dataclass
class Population:
    N: int
    role: np.ndarray          # (N,) role index
    home: np.ndarray          # (N,) concrete location id
    # (N, n_loc_types) -> concrete location id this agent uses for that type
    loc_map: np.ndarray
    n_locations: int
    compliance: np.ndarray    # (N,) propensity to honour a voluntary recommendation
    essential: np.ndarray     # (N,) bool, workplace exempt from lockdown


def build_population(N: int = 500, rng=None, n_offices: int = 6, n_shops: int = 3) -> Population:
    rng = np.random.default_rng() if rng is None else rng

    role = rng.choice(len(ROLES), size=N, p=ROLE_SHARE)

    # Households of size 1-5; children are placed with at least one adult.
    sizes, total = [], 0
    while total < N:
        s = int(rng.choice([1, 2, 3, 4, 5], p=[0.15, 0.30, 0.25, 0.20, 0.10]))
        s = min(s, N - total)
        sizes.append(s)
        total += s
    household = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
    rng.shuffle(household)
    n_households = len(sizes)

    nxt = 0

    def alloc(k: int):
        nonlocal nxt
        ids = np.arange(nxt, nxt + k)
        nxt += k
        return ids

    home_ids = alloc(n_households)
    school_ids = alloc(1)
    fields_ids = alloc(1)
    office_ids = alloc(n_offices)
    shop_ids = alloc(n_shops)
    market_ids = alloc(1)
    church_ids = alloc(1)
    clinic_ids = alloc(1)
    outdoor_ids = alloc(1)

    home = home_ids[household]
    loc_map = np.zeros((N, len(LOC_TYPES)), dtype=np.int32)
    loc_map[:, LOC_IDX["HOME"]] = home
    loc_map[:, LOC_IDX["SCHOOL"]] = school_ids[0]
    loc_map[:, LOC_IDX["MARKET"]] = market_ids[0]
    loc_map[:, LOC_IDX["CHURCH"]] = church_ids[0]
    loc_map[:, LOC_IDX["CLINIC"]] = clinic_ids[0]
    loc_map[:, LOC_IDX["OUTDOORS"]] = outdoor_ids[0]
    loc_map[:, LOC_IDX["BAKERY"]] = shop_ids[rng.integers(0, n_shops, size=N)]
    # Visiting a friend means entering another household's home.
    loc_map[:, LOC_IDX["FRIEND_HOME"]] = home_ids[rng.integers(0, n_households, size=N)]

    work = np.empty(N, dtype=np.int32)
    work[role == ROLE_IDX["essential_worker"]] = fields_ids[0]
    m_off = role == ROLE_IDX["office_worker"]
    work[m_off] = office_ids[rng.integers(0, n_offices, size=m_off.sum())]
    m_shop = role == ROLE_IDX["shopkeeper"]
    work[m_shop] = shop_ids[rng.integers(0, n_shops, size=m_shop.sum())]
    # Roles with no workplace never occupy a WORK slot, but the column must exist.
    m_none = ~(m_off | m_shop | (role == ROLE_IDX["essential_worker"]))
    work[m_none] = home[m_none]
    loc_map[:, LOC_IDX["WORK"]] = work
    # Shopkeepers serve customers at their shop, so their BAKERY is their workplace.
    loc_map[m_shop, LOC_IDX["BAKERY"]] = work[m_shop]

    essential = np.isin(role, [ROLE_IDX[r] for r in ESSENTIAL_ROLES])
    compliance = rng.beta(2.0, 2.0, size=N)

    return Population(
        N=N, role=role, home=home, loc_map=loc_map,
        n_locations=nxt, compliance=compliance, essential=essential,
    )


# ---------------------------------------------------------------------------
# Disease and simulation
# ---------------------------------------------------------------------------


@dataclass
class DiseaseParams:
    latent_days: float = 1.0          # E -> infectious (1 day before symptoms)
    presympt_days: float = 1.0        # infectious but not yet symptomatic
    sympt_days: float = 5.0           # symptomatic infectious period
    asympt_days: float = 5.0
    p_symptomatic: float = 0.60
    p_severe_given_sympt: float = 0.35  # shows "ill" rather than "mild"
    kappa: float = 1.0                  # global transmission scale, calibrated
    prev_bands: tuple = (0.01, 0.025)   # symptomatic prevalence cut-points


@dataclass
class Policy:
    """Scenario controls."""
    feedback: str = "local"            # "none" | "symptoms" | "local"
    lockdown_trigger: float | None = None   # symptomatic prevalence that starts it
    lockdown_days: int = 60
    voluntary: bool = False            # agents may drop discretionary blocks
    awareness_halflife: float | None = None  # behavioural fatigue, in days


@dataclass
class SimResult:
    incidence: np.ndarray
    prevalence: np.ndarray             # infectious
    symptomatic: np.ndarray
    cumulative: np.ndarray
    out_of_home_frac: np.ndarray       # population mean
    out_of_home_sympt: np.ndarray      # among visibly symptomatic agents
    out_of_home_well: np.ndarray       # among agents who look and feel well
    lockdown_active: np.ndarray
    final_size: int
    peak: int
    peak_day: int
    generation_counts: list = field(default_factory=list)


def simulate(pop: Population, bank, dp: DiseaseParams, pol: Policy,
             days: int = 180, seeds: int = 10, rng=None,
             track_generations: bool = False) -> SimResult:
    loc_bank, disc_bank = bank
    rng = np.random.default_rng() if rng is None else rng
    N = pop.N

    state = np.full(N, S, dtype=np.int8)
    timer = np.zeros(N)                      # days left in the current stage
    severity = np.zeros(N, dtype=np.int8)    # 1 = mild, 2 = ill
    infector = np.full(N, -1, dtype=np.int32)
    secondary = np.zeros(N, dtype=np.int32)

    idx0 = rng.choice(N, size=seeds, replace=False)
    state[idx0] = IP
    timer[idx0] = rng.exponential(dp.presympt_days, size=seeds)

    incidence = np.zeros(days, dtype=np.int32)
    prevalence = np.zeros(days, dtype=np.int32)
    symptomatic_ts = np.zeros(days, dtype=np.int32)
    out_of_home = np.zeros(days)
    ooh_sympt = np.full(days, np.nan)
    ooh_well = np.full(days, np.nan)
    lockdown_ts = np.zeros(days, dtype=bool)

    lockdown_until = -1
    closed = np.zeros(len(LOC_TYPES), dtype=bool)

    # Per-agent draw for whether they honour a voluntary recommendation today.
    for day in range(days):
        sympt = np.isin(state, [IS])
        prev_frac = sympt.mean()

        # --- perceived epidemic state -------------------------------------
        awareness = 1.0
        if pol.awareness_halflife:
            awareness = 0.5 ** (day / pol.awareness_halflife)
        eff_prev = prev_frac * awareness
        prev_band = int(np.searchsorted(dp.prev_bands, eff_prev))

        # --- mandatory lockdown -------------------------------------------
        if pol.lockdown_trigger is not None and lockdown_until < 0 and prev_frac >= pol.lockdown_trigger:
            lockdown_until = day + pol.lockdown_days
        active = 0 <= day < lockdown_until
        lockdown_ts[day] = active
        closed[:] = False
        if active:
            for name in LOCKDOWN_CLOSES:
                closed[LOC_IDX[name]] = True

        # --- observable health --------------------------------------------
        # Only symptoms are visible. Exposed, presymptomatic and asymptomatic
        # agents look "well" to themselves, which is what drives silent spread.
        obs = np.zeros(N, dtype=np.int64)
        obs[sympt] = severity[sympt]

        # --- which key is the agent allowed to read? ----------------------
        if pol.feedback == "none":
            key_h = np.zeros(N, dtype=np.int64)
            key_p = np.zeros(N, dtype=np.int64)
        elif pol.feedback == "symptoms":
            key_h = obs
            key_p = np.zeros(N, dtype=np.int64)
        elif pol.feedback == "local":
            key_h = obs
            key_p = np.full(N, prev_band, dtype=np.int64)
        else:
            raise ValueError(f"unknown feedback mode {pol.feedback!r}")

        sched = loc_bank[pop.role, key_h, key_p]        # (N, 48) location types
        dsc = disc_bank[pop.role, key_h, key_p]

        # --- voluntary distancing ------------------------------------------
        if pol.voluntary:
            # Willingness scales with perceived prevalence and personal propensity.
            complies = rng.random(N) < (pop.compliance * min(1.0, eff_prev / dp.prev_bands[-1]))
            sched = np.where(dsc & complies[:, None], LOC_IDX["HOME"], sched)

        # --- mandatory closures --------------------------------------------
        if active:
            shut = closed[sched]
            # Non-essential workplaces close too.
            shut |= (sched == LOC_IDX["WORK"]) & (~pop.essential)[:, None]
            sched = np.where(shut, LOC_IDX["HOME"], sched)

        beta_slot = LOC_BETA[sched]                                   # (N, 48)
        conc = np.take_along_axis(pop.loc_map, sched.astype(np.int64), axis=1)

        away = sched != LOC_IDX["HOME"]
        out_of_home[day] = away.mean()
        if sympt.any():
            ooh_sympt[day] = away[sympt].mean()
        if (~sympt).any():
            ooh_well[day] = away[~sympt].mean()

        # --- transmission over the day's 48 slots ---------------------------
        new_inf = []
        for t in range(SLOTS_PER_DAY):
            here = conc[:, t]
            inf_mask = np.isin(state, INFECTIOUS)
            if not inf_mask.any():
                break
            inf_count = np.bincount(here[inf_mask], minlength=pop.n_locations)
            sus = np.flatnonzero(state == S)
            if sus.size == 0:
                break
            n_inf_here = inf_count[here[sus]]
            active_sus = n_inf_here > 0
            if not active_sus.any():
                continue
            sus = sus[active_sus]
            n_inf_here = n_inf_here[active_sus]
            hazard = dp.kappa * beta_slot[sus, t] * n_inf_here * SLOT_HOURS
            p = -np.expm1(-hazard)
            hit = sus[rng.random(sus.size) < p]
            if hit.size:
                new_inf.append((hit, here[hit], t))

        # --- apply new infections ------------------------------------------
        infected_today = np.concatenate([h for h, _, _ in new_inf]) if new_inf else np.array([], dtype=int)
        if infected_today.size:
            infected_today = np.unique(infected_today)
            state[infected_today] = E
            timer[infected_today] = rng.exponential(dp.latent_days, size=infected_today.size)
            if track_generations:
                for hit, loc_here, t in new_inf:
                    infs = np.flatnonzero(np.isin(state, INFECTIOUS))
                    for a in hit:
                        cand = infs[conc[infs, t] == loc_here[hit == a][0]] if infs.size else np.array([])
                        if cand.size:
                            src = rng.choice(cand)
                            infector[a] = src
                            secondary[src] += 1

        incidence[day] = infected_today.size

        # --- progression ----------------------------------------------------
        # Transitions are resolved against a snapshot of the state at the start
        # of the step. Without this an agent whose timer expires would advance
        # through several compartments in one day (IP -> IS -> R).
        timer -= 1.0
        was = state.copy()
        due = (timer <= 0) & (was != S) & (was != R)

        m = due & (was == E)
        if m.any():
            ids = np.flatnonzero(m)
            symp = rng.random(ids.size) < dp.p_symptomatic
            state[ids[symp]] = IP
            timer[ids[symp]] = rng.exponential(dp.presympt_days, size=int(symp.sum()))
            state[ids[~symp]] = IA
            timer[ids[~symp]] = rng.exponential(dp.asympt_days, size=int((~symp).sum()))

        m = due & (was == IP)
        if m.any():
            ids = np.flatnonzero(m)
            state[ids] = IS
            timer[ids] = rng.exponential(dp.sympt_days, size=ids.size)
            severity[ids] = np.where(rng.random(ids.size) < dp.p_severe_given_sympt, 2, 1)

        m = due & np.isin(was, [IA, IS])
        if m.any():
            ids = np.flatnonzero(m)
            state[ids] = R
            severity[ids] = 0

        prevalence[day] = np.isin(state, INFECTIOUS).sum()
        symptomatic_ts[day] = (state == IS).sum()

    cumulative = np.cumsum(incidence) + seeds
    return SimResult(
        incidence=incidence,
        prevalence=prevalence,
        symptomatic=symptomatic_ts,
        cumulative=cumulative,
        out_of_home_frac=out_of_home,
        out_of_home_sympt=ooh_sympt,
        out_of_home_well=ooh_well,
        lockdown_active=lockdown_ts,
        final_size=int(cumulative[-1]),
        peak=int(prevalence.max()),
        peak_day=int(prevalence.argmax()),
        generation_counts=secondary[secondary > 0].tolist() if track_generations else [],
    )


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def measure_R0(pop, bank, dp: DiseaseParams, rng, n_trials: int = 400) -> float:
    """Mean secondary infections caused by a single index case in a naive population.

    Seeds one infectious agent, runs until it recovers, and counts how many
    susceptibles it infects. Behaviour is held at the no-feedback setting so the
    measurement reflects the contact structure alone.
    """
    loc_bank, _ = bank
    pol = Policy(feedback="none")
    counts = np.zeros(n_trials)

    for i in range(n_trials):
        idx = rng.integers(0, pop.N)
        role_key = (pop.role, np.zeros(pop.N, dtype=np.int64), np.zeros(pop.N, dtype=np.int64))
        sched = loc_bank[role_key]
        conc = np.take_along_axis(pop.loc_map, sched.astype(np.int64), axis=1)
        beta_slot = LOC_BETA[sched]

        dur = rng.exponential(dp.presympt_days)
        symp = rng.random() < dp.p_symptomatic
        dur += rng.exponential(dp.sympt_days if symp else dp.asympt_days)
        n_days = max(1, int(np.ceil(dur)))

        infected = set()
        for _ in range(n_days):
            for t in range(SLOTS_PER_DAY):
                here = conc[:, t]
                share = np.flatnonzero(here == here[idx])
                share = share[share != idx]
                if share.size == 0:
                    continue
                hazard = dp.kappa * beta_slot[share, t] * SLOT_HOURS
                p = -np.expm1(-hazard)
                hit = share[rng.random(share.size) < p]
                infected.update(hit.tolist())
        counts[i] = len(infected)
    return float(counts.mean())


def calibrate_kappa(pop, bank, dp: DiseaseParams, target_R0: float = 1.28,
                    rng=None, n_trials: int = 1500, max_iter: int = 18) -> float:
    """Bisect the global transmission scale so the measured R0 hits the target.

    Each evaluation re-seeds from the same base so R0(kappa) is a deterministic
    function during the search (common random numbers). Without that the
    bisection chases Monte Carlo noise: at 400 trials the standard error on R0
    is around 0.08, which is larger than any sensible tolerance.
    """
    seed = 0 if rng is None else int(rng.integers(0, 2**31 - 1))
    lo, hi = 1e-6, 5.0
    best = dp.kappa
    for _ in range(max_iter):
        mid = float(np.sqrt(lo * hi))
        trial = DiseaseParams(**{**dp.__dict__, "kappa": mid})
        r = measure_R0(pop, bank, trial, np.random.default_rng(seed), n_trials=n_trials)
        best = mid
        if r < target_R0:
            lo = mid
        else:
            hi = mid
    return best
