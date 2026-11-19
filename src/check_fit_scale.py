"""Does the fitting criterion change the result? (a check; the main run stays as it is)

The main fit is least squares on weekly infections, the same error the forecasts are scored with,
so it is driven by the largest weeks (late October and November) more than the small early ones.
Here both models' one fitted number is refitted on a log scale instead (least squares on
log(1 + weekly infections)), so every week counts by its relative error. Everything else is as in
the main run (sir.fit from the same starting points; run_experiment.fit_agent, then the same 100
paired runs). Fit and forecast errors are on the usual scale, as everywhere else.

    COUNTY=sanilac python3 src/check_fit_scale.py      -> counties/sanilac/results/check_fit_scale.txt
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import county, run_experiment as X, sir, data

def log_error(ws):
    """Error of the mean of the runs that count, on a log scale."""
    m = X.run_mean(ws)
    return float(np.sqrt(np.mean((np.log1p(m[:X.FIT]) - np.log1p(X.TARGET[:X.FIT])) ** 2))) if m is not None else np.inf

if __name__ == "__main__":
    r = np.load(county.MAIN); immune, INF, s0 = float(r["immune"]), float(r["infectious"]), int(r["seeds"])
    T, F, NW = X.TARGET, X.FIT, X.NW
    rm = lambda w, a, b: float(np.sqrt(np.mean((w[a:b] - T[a:b]) ** 2)))
    seir = lambda b, cut=0.0: sir.weekly(sir.run(b, data.POP, X.DAYS, immune, s0, INF, cut=cut, cut_day=X.SWITCH), NW)
    lines = []; say = lambda s: (print(s, flush=True), lines.append(s))
    say(f"{data.COUNTY}: fitting criterion (start {s0} from the data; fit and forecast errors on the usual scale)")
    say(f"{'criterion':16s}{'model':22s}{'fitted':>10s}{'fit':>6s}{'forecast':>10s}{'forecast, Nov 18':>18s}"
        f"{'order effect':>14s}{'runs':>6s}")
    def rows(crit, b, k, base, pol):
        for name, w in (("SEIR", seir(b)), ("SEIR told the order", seir(b, X.ORDER_CUT))):
            say(f"{crit:16s}{name:22s}{b:>10.4f}{rm(w, 0, F):>6.0f}{rm(w, F, NW):>10.0f}")
        eff = pol[:, F:].sum() / base[:, F:].sum() - 1                 # over the 7 predicted weeks, as in the main run
        say(f"{crit:16s}{'agent model':22s}{k:>10.4f}{rm(base.mean(0), 0, F):>6.0f}{rm(base.mean(0), F, NW):>10.0f}"
            f"{rm(pol.mean(0), F, NW):>18.0f}{eff:>+14.1%}{len(base):>6d}")
    rows("least squares", float(r["beta"]), float(r["kappa"]), r["base"], r["pol"])
    b = sir.fit(T, F, data.POP, X.DAYS, immune, INF, s0, scale=np.log1p)[0]
    with Pool(X.WORKERS, initializer=X._init) as pool:
        k = X.fit_agent(pool, immune, s0, err=log_error, log=lambda m: print("   " + m, flush=True))[0]
        arms = {arm: np.vstack([x[0] for x in pool.map(X._run, [(k, s0, immune, i, arm) for i in range(X.SEED0, X.SEED0 + X.NRUN)])])
                for arm in ("baseline", "policy")}
    keep = X.alive(arms["baseline"])
    rows("log scale", b, k, arms["baseline"][keep], arms["policy"][keep])
    (county.RESULTS / "check_fit_scale.txt").write_text("\n".join(lines) + "\n")
