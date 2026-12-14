"""The experiment: fit every model on the 7 weeks Sep 16 - Nov 3, then forecast the 7 weeks Nov 4 - Dec 22 without
seeing them. Michigan's order took effect on Nov 18, two weeks into the forecast.

Taken from the data, the same for every model: weekly infections (reported cases / detection rate),
the share already immune, and the number infected at the start (the data's estimate of infections in
the first fitted week); the 10-day reporting delay comes from published delays (data.py). Each model then fits ONE number by least
squares on the same 7 weeks:
    agent model          the multiplier on every place's risk (fit_agent). 100 runs per version,
                         paired by random seed, so the version with the Nov 18 schedules is identical
                         to the one without until Nov 18. Every run draws its own details of the places
                         (who works, studies and socialises with whom: locations.py) and its own starting
                         infections from its seed
    SEIR                 the transmission rate, with the agent model's disease periods (sir.fit)
    SEIR told the order  reference: the fitted SEIR with transmission cut from Nov 18 by a published
                         effect size (fixed in advance)
    (XGBoost is trained separately, on every Michigan county: src/xgb.py)
Scores: RMSE in weekly infections on the 7 fitted weeks and on the 7 predicted weeks, and the
order's effect on infections over the predicted weeks. Infections are simulated from 10 days
before the first reported week (data.REPORT_LAG).

    COUNTY=sanilac python3 src/run_experiment.py      -> counties/sanilac/results/run_experiment.npz
Stability: SEED0=100 runs seeds 100-199 instead (run_experiment_seeds100.npz); DRAW=2 uses the second draw of the
schedules (run_experiment_d2.npz, with risk_values_d2.json from calibrate_risk.py run on that draw).
The people the residents meet whom we do not simulate (coworkers and classmates from outside the county, other riders,
nursing staff from elsewhere) are as infectious as Michigan's people at the time (outside.py); SEIR given the same
infections from outside is a reference row.
Checks: FIT_END=2020-11-18 fits to the 9 weeks up to the order and forecasts the 5 after it, version 1's test
(run_experiment_fit1118.npz); SEASON=1 adds the season to transmission (season.py; run_experiment_season.npz);
OUTSIDE=0 makes the people we do not simulate as infectious as the county's own, as in version 2
(run_experiment_nooutside.npz).
"""
import datetime as dt, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import county, data, outside, season, sim, sir

def _cpus():
    """CPUs this process may use: a container's CPU quota when it has one (Linux cgroup v2: a rented box can report
    112 CPUs while its quota is 27), otherwise the machine's count. Results do not depend on it: each run's seed is
    its run number, whichever worker runs it."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max": return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    return os.cpu_count()

WORKERS = max(2, _cpus() - 2)                 # parallel simulations
NRUN = 100                                   # runs per version, for the fit and the forecast
SEED0 = int(os.environ.get("SEED0", "0"))      # their seeds: SEED0 .. SEED0 + 99
D = data.load()
TARGET = D["infections_est"]; NW = len(TARGET); FIT = D["fit_weeks"]
DAYS = NW * 7
LAG = data.REPORT_LAG                        # days from infection to reported case (see data.py)
SIM_START = data.START - dt.timedelta(days=LAG)
SWITCH = (data.MANDATE - SIM_START).days     # the change, in infection time
# the number infected at the start, from the data: the infections it estimates for the first fitted week
# (infected in the 7 days from the start). Both models start with these people, each at a random point of
# their infection (the share in each stage in proportion to how long the stage lasts).
START_INFECTED = int(round(TARGET[0]))
# SEIR told the order: transmission cut from Nov 18 by the published effect of the order's main measure,
# closing high-risk face-to-face businesses (bars, restaurants): 18%, 95% range -8 to 40%
# (Brauner et al. 2021, Science 371:eabd9338; 41 countries, spring 2020). Fixed in advance, not fitted.
ORDER_CUT, ORDER_CUT_RANGE = 0.18, (-0.08, 0.40)
G = {}
OUTSIDE = outside.ON                         # infections from outside the county (outside.py); OUTSIDE=0: version 2
OUT = county.MAIN.with_name(county.MAIN.stem + (f"_seeds{SEED0}" if SEED0 else "") + season.TAG
                            + outside.TAG + data.FIT_TAG + ".npz")

def _init():
    """Each worker loads the county's residents (with their fixed places) and the schedule sets once."""
    pop = dict(np.load(county.POP_FILE, allow_pickle=True)); pop["n"] = len(pop["age"])
    G["pop"] = pop
    G["base"] = sim.load_schedules(county.SCHED_BASE)
    G["pol"] = sim.load_schedules(county.SCHED_POL)
    G["risk"] = sim.risk_values()
    G["outside"] = outside.series(SIM_START, DAYS, pop, G["base"]) if OUTSIDE else None

def _weekly(r):
    return r["daily_infections"][:DAYS].reshape(NW, 7).sum(1)

def _run(args):
    kappa, seeds, immune, seed, arm, *ages = args          # ages: optional (lo, hi) of the starting infections
    dz = sim.Disease(kappa=kappa, seeds=seeds, initial_immune=immune, seed_ages=ages[0] if ages else None,
                     risk=G["risk"])
    kw = dict(sched_after=G["pol"], switch_day=SWITCH) if arm == "policy" else {}
    r = sim.simulate(G["pop"], G["base"], dz, SIM_START, DAYS,
                     rng=np.random.default_rng(seed), record_where=(arm != "fit"), outside=G["outside"], **kw)
    return _weekly(r), r["where"], r["attack"]

def initial_immunity():
    """Share infected before the simulation starts: the county's cases reported before
    Sep 16 (infected before about Sep 6), corrected by the serology-measured detection rate
    at that date. Not fitted."""
    cum = data._cum(data.COUNTY)
    c = cum[max(d for d in cum if d < data.START)]
    det = float(data.detection_rate([data.START])[0])
    return c / det / data.POP, c, det

def fit_rmse(w):
    return float(np.sqrt(np.mean((w[:FIT] - TARGET[:FIT]) ** 2)))

def alive(w):
    """Runs whose outbreak is still going in the last fitted week. The real one was (hundreds of infections
    that week), so a run that died out before then is not a possible world; only the others count."""
    return np.asarray(w)[..., FIT - 1] > 0

def run_mean(ws):
    """Mean weekly infections over the runs that count (alive); None if none does."""
    ws = np.asarray(ws); ws = ws[alive(ws)]
    return ws.mean(0) if len(ws) else None

def fit_error(ws):
    """Fit error of the mean of the runs that count; infinite if none does."""
    m = run_mean(ws)
    return fit_rmse(m) if m is not None else np.inf

def fit_agent(pool, immune, seeds, ages=None, err=fit_error, log=print):
    """Least squares on the fitted weeks for the agent model's one fitted number, the multiplier on every
    place's risk, with `seeds` infected at the start. The model is random, so a multiplier's error is that
    of the mean of its runs (leaving out runs that died out, see alive):
        coarse  0.5 to 5.66 in steps of x1.41, the first 20 runs (seeds SEED0 to SEED0 + 19), widened if the best is at an end
        fine    steps of 9% (2^(1/8)) around the best, all 100 runs (the runs the forecast uses,
                so the error of the fit is the one reported), moved until the best is inside
        final   steps of 3% (2^(1/24)) around that best, all 100 runs, moved until the best is inside: the
                multiplier is then known to about 1.5%, close to SEIR's, which is solved exactly
    ages: optional age range of the starting infections (check_start.py); err: the error of a multiplier's
    runs (check_fit_scale.py passes another). Returns (multiplier, its error, on_edge)."""
    def score(ks, reps):
        jobs = [(k, seeds, immune, SEED0 + r, "fit", ages) for k in ks for r in range(reps)]
        acc = {}
        for (k, *_), (w, *_) in zip(jobs, pool.map(_run, jobs)):
            acc.setdefault(k, []).append(w)
        return {k: err(v) for k, v in acc.items()}
    kg = [0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0, 5.66]
    for it in range(6):
        sc = score(kg, 20); k = min(sc, key=sc.get)
        log(f"ABM  coarse {it}: multiplier {k}  fit RMSE {sc[k]:.1f} (20 runs)   grid {kg[0]}-{kg[-1]}")
        if k == kg[0]: kg = [round(kg[0] * 2 ** (-i / 2), 4) for i in (3, 2, 1)] + kg
        elif k == kg[-1]: kg = kg + [round(kg[-1] * 2 ** (i / 2), 4) for i in (1, 2, 3)]
        else: break
    else:
        log("WARNING: coarse optimum still at the end of the grid")
    fine = {}                                    # 100-run errors, kept when the grid moves
    for it in range(8):
        ks = sorted({round(k * 2 ** (i / 8), 4) for i in (-2, -1, 0, 1, 2)})
        fine.update(score([x for x in ks if x not in fine], NRUN))
        k = min(fine, key=fine.get); edge = k in (ks[0], ks[-1])
        log(f"ABM  fine {it}: multiplier {k}  fit RMSE {fine[k]:.1f} (100 runs)   grid {ks[0]}-{ks[-1]}"
            + ("   (at the edge: moving the grid)" if edge else ""))
        if not edge: break
    # added 2026-11-17, before the run it is used in: the 9% steps left the agent model's fit coarser than SEIR's
    for it in range(8):
        ks = sorted({round(k * 2 ** (i / 24), 4) for i in (-1, 0, 1)})
        fine.update(score([x for x in ks if x not in fine], NRUN))
        k = min(fine, key=fine.get); edge = k in (ks[0], ks[-1])
        log(f"ABM  final {it}: multiplier {k}  fit RMSE {fine[k]:.1f} (100 runs)   grid {ks[0]}-{ks[-1]}"
            + ("   (at the edge: moving the grid)" if edge else ""))
        if not edge: break
    return k, fine[k], edge

if __name__ == "__main__":
    t0 = time.time()
    immune, c0, det0 = initial_immunity()
    print(f"reported weeks {D['dates'][0]} .. {D['dates'][-1]} ({NW}), fit on first {FIT}; "
          f"infections simulated from {SIM_START} ({LAG}-day reporting delay), change on day {SWITCH}")
    print(f"already immune {immune:.2%}  ({c0} reported cases before {data.START:%b %d} / detection {det0:.0%})")
    print(f"infected at the start {START_INFECTED}  (the data's estimate for the first fitted week), both models")

    # ---- SEIR: the agent model's disease periods; the transmission rate fitted by least squares
    pop0 = np.load(county.POP_FILE, allow_pickle=True)
    INFECTIOUS = sim.mean_infectious_days(pop0["age"], sim.Disease())
    beta, b_edge = sir.fit(TARGET, FIT, data.POP, DAYS, immune, INFECTIOUS, START_INFECTED)
    seir = lambda cut=0.0: sir.weekly(sir.run(beta, data.POP, DAYS, immune, START_INFECTED, INFECTIOUS,
                                              cut=cut, cut_day=SWITCH), NW)
    sir_w = seir()
    print(f"SEIR fitted: transmission rate {beta:.4f} per day (R0 {beta * INFECTIOUS:.2f})  fit RMSE {fit_rmse(sir_w):.1f}"
          f"   latent {sir.LATENT:g} d, infectious {INFECTIOUS:.2f} d   {'(AT A BOUND - check)' if b_edge else ''}")
    extra = {}
    if OUTSIDE:                                  # outside.py; SEIR given the same infections from outside (a reference)
        pop1 = dict(np.load(county.POP_FILE, allow_pickle=True)); base1 = sim.load_schedules(county.SCHED_BASE)
        ox = outside.series(SIM_START, DAYS, pop1, base1); eps = outside.eps(pop1, base1, sim.risk_values())
        kw_o = dict(outside=ox["all"], eps=eps)
        beta_o, bo_edge = sir.fit(TARGET, FIT, data.POP, DAYS, immune, INFECTIOUS, START_INFECTED, **kw_o)
        seir_o = lambda cut=0.0: sir.weekly(sir.run(beta_o, data.POP, DAYS, immune, START_INFECTED, INFECTIOUS,
                                                    cut=cut, cut_day=SWITCH, **kw_o), NW)
        extra = dict(sir_outside=seir_o(), sir_outside_order=seir_o(ORDER_CUT), beta_outside=beta_o, eps=eps,
                     outside_share=ox["all"], at_work=ox["at_work"], at_school=ox["at_school"])
        print(f"outside the county: Michigan infectious {ox['all'][0]:.3%} on day 0, {ox['all'][-1]:.3%} on the last day "
              f"(held from the last week reported before {data.FIT_END:%b %d}); at work x{ox['at_work']:.2f}, "
              f"at school x{ox['at_school']:.2f}; SEIR's share of contact with them {eps:.3f}")
        print(f"SEIR with them fitted: transmission rate {beta_o:.4f} per day  fit RMSE {fit_rmse(extra['sir_outside']):.1f}"
              f"   {'(AT A BOUND - check)' if bo_edge else ''}")

    with Pool(WORKERS, initializer=_init) as pool:
        # ---- agent model: the multiplier fitted by least squares on the same weeks
        kappa, e2, edge = fit_agent(pool, immune, START_INFECTED)
        print(f"ABM  fitted: multiplier {kappa}  fit RMSE {e2:.1f}   {'(AT THE GRID EDGE - check)' if edge else ''}")
        # ---- the same 100 runs per version, paired by seed; runs whose outbreak died out before the last
        # fitted week are dropped from both (the versions are identical until the change, so they drop the same)
        res = {arm: pool.map(_run, [(kappa, START_INFECTED, immune, SEED0 + r, arm) for r in range(NRUN)])
               for arm in ("baseline", "policy")}
    keep = alive(np.vstack([x[0] for x in res["baseline"]])); run_seeds = SEED0 + np.flatnonzero(keep)
    print(f"ABM  runs that died out before the last fitted week (dropped): {NRUN - keep.sum()} of {NRUN}")
    arms = {}
    for arm, rr in res.items():
        rr = [x for x, k in zip(rr, keep) if k]
        arms[arm] = dict(weekly=np.vstack([x[0] for x in rr]), where=np.mean([x[1] for x in rr], 0),
                         attack=float(np.mean([x[2] for x in rr])))
    base, pol = arms["baseline"]["weekly"], arms["policy"]["weekly"]
    assert abs(fit_rmse(base.mean(0)) - e2) < 1e-9, "the forecast runs are not the fitted runs"

    sir_order = seir(ORDER_CUT); sir_order_lo, sir_order_hi = (seir(c) for c in ORDER_CUT_RANGE)
    err = lambda w, a, b: float(np.sqrt(np.mean((w[a:b] - TARGET[a:b]) ** 2)))
    print(f"\nRMSE, infections per week            {FIT} fitted weeks   {NW - FIT} predicted weeks")
    rows = [("SEIR", sir_w), ("agent model, no change", base.mean(0)), ("agent model, Nov 18 schedules", pol.mean(0))]
    rows += [(f"(ref) SEIR told the order, {ORDER_CUT:.0%} cut", sir_order)]
    if OUTSIDE:
        rows += [("(ref) SEIR, infections from outside", extra["sir_outside"]),
                 ("(ref) the same, told the order", extra["sir_outside_order"])]
    for name, w in rows:
        print(f"  {name:36s}{err(w, 0, FIT):>14.0f}{err(w, FIT, NW):>18.0f}")
    sw = SWITCH // 7
    print(f"versions identical in the first {sw} weeks, before the change can reach reported cases: "
          f"{np.array_equal(base[:, :sw], pol[:, :sw])}")
    # the order's effect on infections over the 5 predicted weeks, for the agent model and for SEIR told the order
    b_tot, p_tot = base[:, FIT:].sum(1), pol[:, FIT:].sum(1); on = b_tot > 0
    effect, seir_effect = p_tot.sum() / b_tot.sum() - 1, sir_order[FIT:].sum() / sir_w[FIT:].sum() - 1
    print(f"effect of the order on infections over the {NW - FIT} predicted weeks: agent model {effect:+.1%} "
          f"(lower in {np.mean(p_tot[on] < b_tot[on]):.0%} of the {on.sum()} kept runs); "
          f"SEIR told an {ORDER_CUT:.0%} cut in transmission {seir_effect:+.1%}")
    np.savez(OUT, target=TARGET, reported=D["reported"], detection=D["detection"],
             dates=np.array([str(x) for x in D["dates"]]), fit_weeks=FIT, mandate_week=D["mandate_week"],
             sir=sir_w, sir_order=sir_order, sir_order_lo=sir_order_lo, sir_order_hi=sir_order_hi,
             order_cut=ORDER_CUT, base=base, pol=pol,
             where_base=arms["baseline"]["where"], where_pol=arms["policy"]["where"],
             kappa=kappa, seeds=START_INFECTED, immune=immune, beta=beta, infectious=INFECTIOUS,
             order_effect=effect, seir_order_effect=seir_effect, run_seeds=run_seeds, n_runs=NRUN,
             lag=LAG, risk=np.array(sim.Disease().risk), places=np.array(sim.PLACES), seed0=SEED0, draw=county.DRAW,
             **extra)
    print(f"saved {OUT}   [{(time.time()-t0)/60:.0f} min]")
