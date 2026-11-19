"""Is the fitted transmission level plausible? The SAR each kind of place gives at the fitted
multiplier, next to its measured value and 95% range (same exposure calculation and the same
sampled index cases as calibrate_risk.py, so at multiplier 1 every SAR equals its measured value).

    COUNTY=sanilac python3 src/check_sar.py      -> counties/sanilac/results/check_sar.txt
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_risk as C, county, data, locations as L, sim

# 95% ranges of the measured SARs (Thompson et al. 2021, Table 1; Hershow et al. 2021 for schools)
RANGE = {L.HOME: (0.174, 0.248), L.WORK: (0.0, 0.039), L.HEALTH: (0.010, 0.069), L.GATHER: (0.038, 0.081),
         L.FOOD: (0.003, 0.021), L.STORE: (0.003, 0.021), L.CHURCH: (0.003, 0.021), L.REC: (0.003, 0.021),
         L.CAR: (0.003, 0.098), L.SCHOOL: (0.003, 0.016)}

if __name__ == "__main__":
    kappa = float(np.load(county.MAIN)["kappa"])
    pop = dict(np.load(county.POP_FILE, allow_pickle=True))
    X = C.exposures(pop, sim.load_schedules(county.SCHED_BASE), sim.Disease(risk=(1.0,) * len(L.PLACES)),
                    np.random.default_rng(2020))                   # same places and index cases as calibrate_risk
    risk = json.loads(sim.RISK_FILE.read_text())
    sar = lambda k, m: float(np.mean(-np.expm1(-m * risk[L.PLACES[k]]["rate"] * X[k][1] * X[k][0])))
    lines = [f"{data.COUNTY}: SAR of each place at the fitted multiplier {kappa:g}",
             f"{'place':12s}{'measured (95% range)':>24s}{'multiplier 1':>14s}{'fitted':>9s}"]
    for k, (lo, hi) in RANGE.items():
        s = sar(k, kappa)
        lines.append(f"{L.PLACES[k]:12s}{C.TARGET[k]:>9.1%} ({lo:.1%}-{hi:.1%}){sar(k, 1.0):>12.1%}{s:>9.1%}"
                     f"   {'inside' if lo <= s <= hi else 'above' if s > hi else 'below'}")
    print("\n".join(lines)); (county.RESULTS / f"check_sar{'' if county.DRAW == 1 else '_d2'}.txt").write_text("\n".join(lines) + "\n")
