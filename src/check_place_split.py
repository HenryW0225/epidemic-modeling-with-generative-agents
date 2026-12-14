"""Can the 7 fitted weeks tell apart the risk at home from the risk everywhere else?
(the professors' question about fitting each place's risk from the data)

The main run fits one multiplier on every place's measured risk. Here homes (and care homes) and
every other place get their own multiplier: each 0.5, 0.71, 1, 1.41 or 2 times the fitted one
(a 5 x 5 grid). Every point is scored as in the main run: the same starting infections and the same
100 runs (seeds 0-99), so the middle point is the main fit itself. For the splits that fit within
25% of the best, the same 100 runs forecast the 7 weeks with the Nov 18 schedules.

    COUNTY=sanilac python3 src/check_place_split.py      -> counties/sanilac/results/check_place_split.txt
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import county, run_experiment as X, sim, locations as L, data

K = (0.5, 0.71, 1.0, 1.41, 2.0)
HOMES = {L.HOME, L.CARE}
P = {}

def _run(a):
    kh, ko, seed, arm = a
    risk = tuple(r * (kh if i in HOMES else ko) for i, r in enumerate(X.G["risk"]))
    dz = sim.Disease(kappa=P["kappa"], risk=risk, seeds=P["seeds"], initial_immune=P["immune"])
    kw = dict(sched_after=X.G["pol"], switch_day=X.SWITCH) if arm == "policy" else {}
    r = sim.simulate(X.G["pop"], X.G["base"], dz, X.SIM_START, X.DAYS,
                     rng=np.random.default_rng(seed), record_where=False, outside=X.G["outside"], **kw)
    return X._weekly(r)

def _init(kappa, seeds, immune):
    P.update(kappa=kappa, seeds=seeds, immune=immune); X._init()

if __name__ == "__main__":
    r = np.load(county.MAIN); kappa, seeds, immune = float(r["kappa"]), int(r["seeds"]), float(r["immune"])
    T, F = X.TARGET, X.FIT
    rm = lambda w, a, b: float(np.sqrt(np.mean((w[a:b] - T[a:b]) ** 2)))
    with Pool(X.WORKERS, initializer=_init, initargs=(kappa, seeds, immune)) as pool:
        def runs(points, arm):
            jobs = [(kh, ko, X.SEED0 + i, arm) for kh, ko in points for i in range(X.NRUN)]
            res = {}
            for (kh, ko, *_), w in zip(jobs, pool.map(_run, jobs)): res.setdefault((kh, ko), []).append(w)
            return res
        base = runs([(kh, ko) for kh in K for ko in K], "baseline")
        fit = {p: X.fit_error(v) for p, v in base.items()}
        assert abs(fit[(1.0, 1.0)] - X.fit_rmse(r["base"].mean(0))) < 1e-9, "the middle point is not the main fit"
        best = min(fit.values()); near = sorted((p for p in fit if fit[p] <= 1.25 * best), key=fit.get)
        pol = runs(near, "policy")
    lines = [f"{data.COUNTY}: fit error on the {F} fitted weeks; rows: homes, columns: everywhere else (times the fitted "
             f"multiplier {kappa:g}); start {seeds}; the middle point is the main fit",
             "        " + "".join(f"{k:>7}" for k in K)]
    lines += [f"{kh:>6}  " + "".join(f"{fit[(kh, ko)]:>7.0f}" for ko in K) for kh in K]
    lines.append(f"best fit {best:.0f}; splits within 25% of it:")
    for kh, ko in near:
        keep = X.alive(np.array(base[(kh, ko)]))                       # the same runs, as in run_experiment
        lines.append(f"   homes x{kh}, everywhere else x{ko}: fit {fit[(kh, ko)]:.0f}, forecast with the Nov 18 schedules "
                     f"{rm(np.array(pol[(kh, ko)])[keep].mean(0), F, len(T)):.0f}")
    print("\n".join(lines)); (county.RESULTS / "check_place_split.txt").write_text("\n".join(lines) + "\n")
