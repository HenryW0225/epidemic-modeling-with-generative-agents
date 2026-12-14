"""XGBoost: a machine-learning forecaster trained on every Michigan county's case history.

The same task as the other models: using only data up to Nov 3, 2020, forecast this county's
weekly infections for the 7 weeks Nov 4 - Dec 22 (Michigan's order took effect on Nov 18).

    data      weekly reported cases (NYT) for all 83 Michigan counties, in the experiment's
              Wednesday-to-Tuesday weeks, from the first full week of April 2020 to Nov 3
    input     the last 4 weeks of cases per 100,000 residents (log scale)
    output    cases per 100,000 h weeks later (log scale); one model for each h = 1..7
    settings  tree depth and number of trees chosen on the last 5 weeks before the forecast starts
              (validation), then refit on everything up to Nov 3; nothing after Nov 3 is used
    scoring   forecast cases are turned into infections with the last fitted week's detection rate (that week's rate
              in every model's target; the forecast weeks' own rates are not used), and scored with the same error as
              every other model
The order is not an input: no Michigan county had such an order in the training data.

Runs in the project's native Python with XGBoost (see README):
    COUNTY=sanilac arch -arm64 .venv-xgb/bin/python src/xgb.py      -> counties/sanilac/results/xgb.npz
"""
import csv, datetime as dt, itertools, sys
from pathlib import Path
import numpy as np
import xgboost as xgb
sys.path.insert(0, str(Path(__file__).resolve().parent))
import county, data

LAGS, VALID_WEEKS = 4, 5
GRID = dict(max_depth=(2, 3, 4), n_estimators=(100, 300, 600))
FIXED = dict(learning_rate=0.05, subsample=0.8, random_state=0, n_jobs=4)
FIRST_WEEK = dt.date(2020, 4, 1)          # weeks before April are too sparse (first Michigan case: Mar 10)

def weekly_rates():
    """Weekly reported cases per 100,000 for every Michigan county, on the experiment's weeks."""
    pop = {r["fips"]: int(r["pop2020"]) for r in csv.DictReader(open(county.SHARED / "mi_county_pop2020.csv"))}
    cum = {}
    for r in csv.DictReader(open(county.SHARED / "nyt2020_mi.csv")):
        if r["fips"] in pop and r["cases"]:
            cum.setdefault(r["fips"], {})[dt.date.fromisoformat(r["date"])] = int(r["cases"])
    weeks = [data.START - dt.timedelta(7 * k) for k in range(1, 30) if data.START - dt.timedelta(7 * k) >= FIRST_WEEK][::-1]
    weeks += [data.START + dt.timedelta(7 * k) for k in range(0, 20) if data.START + dt.timedelta(7 * k + 6) <= data.END]
    rates = {}
    for f, c in cum.items():
        before = lambda d: max([c[x] for x in c if x <= d], default=0)
        rates[f] = np.array([max(before(w + dt.timedelta(6)) - before(w - dt.timedelta(1)), 0) for w in weeks]) / pop[f] * 1e5
    return weeks, rates, pop

def samples(rates, weeks, last_target, h):
    """(last 4 weeks, value h weeks later) for every county, with the target week <= last_target."""
    X, y, tw = [], [], []
    for r in rates.values():
        z = np.log1p(r)
        for t in range(LAGS - 1, len(weeks) - h):
            if weeks[t + h] > last_target: break
            X.append(z[t - LAGS + 1:t + 1]); y.append(z[t + h]); tw.append(weeks[t + h])
    return np.array(X), np.array(y), np.array(tw)

def main(out=county.RESULTS / f"xgb{data.FIT_TAG}.npz"):
    weeks, rates, pop = weekly_rates()
    D = data.load(); F, NW = D["fit_weeks"], len(D["dates"])
    HORIZONS = range(1, NW - F + 1)                              # 1..7 weeks ahead
    last_fit = data.FIT_END - dt.timedelta(1)                    # Nov 3: the last day any model may see
    valid_from = data.FIT_END - dt.timedelta(7 * VALID_WEEKS)    # validation targets: the last 5 weeks before
    # settings: train on targets before the validation weeks, score on the validation weeks
    score = {}
    for depth, trees in itertools.product(GRID["max_depth"], GRID["n_estimators"]):
        err = []
        for h in HORIZONS:
            X, y, tw = samples(rates, weeks, last_fit, h)
            tr, va = tw < valid_from, tw >= valid_from
            m = xgb.XGBRegressor(max_depth=depth, n_estimators=trees, **FIXED).fit(X[tr], y[tr])
            err.append(np.mean((m.predict(X[va]) - y[va]) ** 2))
        score[(depth, trees)] = float(np.sqrt(np.mean(err)))
    depth, trees = min(score, key=score.get)
    # refit on everything up to Nov 3 and forecast this county from its last 4 fitted weeks
    fips = next(r["fips"] for r in csv.DictReader(open(county.SHARED / "mi_county_pop2020.csv")) if r["county"] == data.COUNTY)
    t_last = weeks.index(D["dates"][F - 1])
    x_now = np.log1p(rates[fips][t_last - LAGS + 1:t_last + 1])
    pred_cases = np.full(NW, np.nan)
    for h in HORIZONS:
        X, y, _ = samples(rates, weeks, last_fit, h)
        m = xgb.XGBRegressor(max_depth=depth, n_estimators=trees, **FIXED).fit(X, y)
        pred_cases[F - 1 + h] = np.expm1(m.predict(x_now[None, :])[0]) * pop[fips] / 1e5
    pred_inf = pred_cases / D["detection"][F - 1]                 # the last fitted week's rate
    T = D["infections_est"]
    rm = float(np.sqrt(np.mean((pred_inf[F:] - T[F:]) ** 2)))
    print(f"{data.COUNTY}: XGBoost trained on {len(rates)} Michigan counties, {weeks[0]} to {last_fit}; "
          f"settings by validation: depth {depth}, {trees} trees (validation RMSE, log scale: "
          + ", ".join(f"{k[0]}/{k[1]} {v:.3f}" for k, v in sorted(score.items())) + ")")
    print(f"   forecast infections {np.round(pred_inf[F:]).astype(int).tolist()}  real {np.round(T[F:]).astype(int).tolist()}  "
          f"RMSE {rm:.0f}")
    np.savez(out, xgb=pred_inf, xgb_cases=pred_cases, depth=depth, trees=trees, fips=fips,
             n_counties=len(rates), first_week=str(weeks[0]))

if __name__ == "__main__":
    main()
