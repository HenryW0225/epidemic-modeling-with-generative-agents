"""Can the 7 fitted weeks pin down more of SEIR's numbers? (the professors' question)

SEIR has four: transmission rate, latent period, infectious period and the number infected at the
start. The main run fits only the transmission rate: the periods are the agent model's and the start
comes from the data. Here all four are fitted at once by the same least squares, the periods allowed
1-7 days (latent) and 2-14 days (infectious), starting from 3 values of each number as the main fit
does (3^4 = 81 starting points).

    COUNTY=sanilac python3 src/check_seir_params.py      -> counties/sanilac/results/check_seir_params.txt
"""
import itertools, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
import county, run_experiment as X, sir, data

if __name__ == "__main__":
    r = np.load(county.MAIN); immune, INF, s0 = float(r["immune"]), float(r["infectious"]), int(r["seeds"])
    T, F, NW = X.TARGET, X.FIT, X.NW
    rm = lambda w, a, b: float(np.sqrt(np.mean((w[a:b] - T[a:b]) ** 2)))
    wk = lambda b, L, I, s: sir.weekly(sir.run(b, data.POP, X.DAYS, immune, s, I, latent=L), NW)
    w1 = wk(float(r["beta"]), sir.LATENT, INF, s0)
    # rate, latent, infectious, start; the last three on a log scale
    lo, hi = [0.0, np.log(1.0), np.log(2.0), np.log(1e-3)], [sir.BETA_MAX, np.log(7.0), np.log(14.0), np.log(1e4)]
    starts = itertools.product(sir.STARTS, np.log([1.5, 3.0, 6.0]), np.log([3.0, 6.0, 12.0]), np.log([s0 / 10, s0, s0 * 10]))
    best = min((least_squares(lambda x: wk(x[0], *np.exp(x[1:]))[:F] - T[:F], list(x0), bounds=(lo, hi)) for x0 in starts),
               key=lambda q: q.cost)
    b, L, I, s = best.x[0], *np.exp(best.x[1:]); w = wk(b, L, I, s); e = rm(w, 0, F)
    lines = [f"{data.COUNTY}: SEIR, one number fitted (start {s0} from the data, periods fixed at {sir.LATENT:g} and "
             f"{INF:.1f} days): fit {rm(w1, 0, F):.1f}, forecast {rm(w1, F, NW):.0f}",
             f"{data.COUNTY}: SEIR, all four fitted: fit {e:.1f} ({1 - e / rm(w1, 0, F):.0%} better), latent {L:.1f} d, "
             f"infectious {I:.1f} d, start {s:.1f}, R0 {b * I:.2f}, forecast {rm(w, F, NW):.0f}"
             + ("   <- periods at the edge of the allowed range" if min(L - 1.0, 7.0 - L, I - 2.0, 14.0 - I) < 0.05 else "")]
    print("\n".join(lines)); (county.RESULTS / "check_seir_params.txt").write_text("\n".join(lines) + "\n")
