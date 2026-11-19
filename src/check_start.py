"""Who and how many are infected at the start: does it change the result?

The main run starts both models with the number the data give (the infections it estimates for the
first fitted week), random residents. Here that number is set to 2, 4, 8, 16, 32 and 64, or kept but
with everyone aged 20-29, the most-infected age group in late summer 2020 (Boehmer et al. 2020,
MMWR 69:1404). Each time only the transmission level is refitted, exactly as in the main run
(run_experiment.fit_agent; sir.fit for SEIR, which has no ages), and the same 100 paired runs
forecast the 7 weeks.

    COUNTY=sanilac python3 src/check_start.py      -> counties/sanilac/results/check_start.txt
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import county, run_experiment as X, sir, data

STARTS = (2, 4, 8, 16, 32, 64)

if __name__ == "__main__":
    r = np.load(county.MAIN); k0, s0, immune, INF = float(r["kappa"]), int(r["seeds"]), float(r["immune"]), float(r["infectious"])
    T, F, NW = X.TARGET, X.FIT, X.NW
    rm = lambda w, a, b: float(np.sqrt(np.mean((w[a:b] - T[a:b]) ** 2)))
    effect = lambda b, p: p[:, F:].sum() / b[:, F:].sum() - 1          # over the 7 predicted weeks, as in the main run
    lines = []; say = lambda s: (print(s, flush=True), lines.append(s))
    say(f"{data.COUNTY}: number infected at the start (main run: {s0}, from the data); only the transmission level refitted")
    say(f"{'agent model':28s}{'start':>7s}{'multiplier':>12s}{'fit':>7s}{'forecast, no change':>22s}{'forecast, Nov 18':>18s}"
        f"{'order effect':>14s}{'runs':>7s}")
    variants = [("from the data (main run)" if s == s0 else f"start {s}", s, None) for s in sorted(set(STARTS) | {s0})]
    with Pool(X.WORKERS, initializer=X._init) as pool:
        for name, seeds, ages in variants + [("young adults (20-29)", s0, (20, 29))]:
            k = k0 if ages is None and seeds == s0 else \
                X.fit_agent(pool, immune, seeds, ages=ages, log=lambda m: print("   " + m, flush=True))[0]
            arms = {arm: np.vstack([x[0] for x in pool.map(X._run, [(k, seeds, immune, i, arm, ages) for i in range(X.SEED0, X.SEED0 + X.NRUN)])])
                    for arm in ("baseline", "policy")}
            keep = X.alive(arms["baseline"]); b, p = arms["baseline"][keep], arms["policy"][keep]   # as run_experiment
            say(f"{name:28s}{seeds:>7d}{k:>12.3f}{rm(b.mean(0), 0, F):>7.0f}{rm(b.mean(0), F, NW):>22.0f}"
                f"{rm(p.mean(0), F, NW):>18.0f}{effect(b, p):>+14.1%}{int(keep.sum()):>7d}")
    say(f"\n{'SEIR':28s}{'start':>7s}{'rate/day':>12s}{'fit':>7s}{'forecast':>22s}")
    for name, s, _ in variants:
        b = float(r["beta"]) if s == s0 else sir.fit(T, F, data.POP, X.DAYS, immune, INF, s)[0]
        w = sir.weekly(sir.run(b, data.POP, X.DAYS, immune, s, INF), NW)
        say(f"{name:28s}{s:>7d}{b:>12.4f}{rm(w, 0, F):>7.0f}{rm(w, F, NW):>22.0f}")
    (county.RESULTS / "check_start.txt").write_text("\n".join(lines) + "\n")
