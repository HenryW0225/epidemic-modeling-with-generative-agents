"""Classical SEIR model, the standard compartmental baseline.

Same disease as the agent model: latent 3 days, then infectious for the agent model's average
infectious time (each stage weighted by how infectious it is; sim.mean_infectious_days). Solved
as the usual differential equations, accurately rather than in day-long steps.

Starts like the agent model: the share of residents already immune and the number infected at the
start come from the data, and the people infected at the start are split between the latent and
infectious stages in proportion to how long each lasts. One number is fitted, as for the agent
model: the transmission rate, by least squares on the fitted weeks (solved directly).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

LATENT = 3.0                        # days, as in the agent model
BETA_MAX = 3.0
STARTS = (0.15, 0.3, 0.6)           # starting points of the least squares (rate per day)

def run(beta, pop, days, init_immune, seeds, infectious, latent=LATENT, cut=0.0, cut_day=None):
    """New infections on each day. cut: share of transmission removed from day cut_day on
    (how a policy enters an SEIR model)."""
    def f(t, y, b):
        S, E, I, C = y
        new = b * S * I / pop
        return [-new, new - E / latent, E / latent - I / infectious, new]
    e0 = seeds * latent / (latent + infectious)
    y = [pop * (1 - init_immune) - seeds, e0, seeds - e0, 0.0]
    cum, t0 = [0.0], 0
    for t1, b in (((cut_day, beta), (days, beta * (1 - cut))) if cut_day is not None and cut_day < days
                  else ((days, beta),)):
        sol = solve_ivp(f, (t0, t1), y, args=(b,), t_eval=np.arange(t0, t1 + 1), rtol=1e-9, atol=1e-9)
        cum += list(sol.y[3][1:]); y, t0 = sol.y[:, -1], t1
    return np.diff(cum)

def weekly(daily, nw):
    return daily[:nw * 7].reshape(nw, 7).sum(1)

def fit(target, weeks, pop, days, init_immune, infectious, seeds, scale=lambda x: x):
    """Transmission rate by least squares on the first `weeks` weekly values, with `seeds` infected
    at the start, from each of STARTS; the best is kept. scale: applied to model and data before
    the error (check_fit_scale.py fits on a log scale). Returns (beta, on_edge)."""
    nw = days // 7
    resid = lambda x: scale(weekly(run(x[0], pop, days, init_immune, seeds, infectious), nw)[:weeks]) - scale(target[:weeks])
    best = min((least_squares(resid, [b0], bounds=([0.0], [BETA_MAX])) for b0 in STARTS), key=lambda r: r.cost)
    beta = float(best.x[0])
    return beta, not (1e-3 < beta < BETA_MAX * 0.999)
