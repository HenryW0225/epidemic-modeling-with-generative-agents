"""
Classical compartmental baseline for the generative-agent epidemic project.

This is the Objective 2 comparison arm: deterministic and stochastic SEIR models
parameterised for seasonal influenza, against which the agent-based model is
meant to be compared.

Disease parameters follow the grant proposal (Table: Influenza-specific settings):
    R0                  ~ 1.28   (Biggerstaff et al. 2014, median seasonal flu)
    latent period       ~ 2 days (CDC Yellow Book)
    infectious period   ~ 6 days (1 day pre-symptomatic + ~5 days symptomatic)
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


@dataclass(frozen=True)
class FluParams:
    """Seasonal influenza parameters from the proposal."""

    R0: float = 1.28
    latent_days: float = 2.0
    infectious_days: float = 6.0
    N: int = 500

    @property
    def sigma(self) -> float:
        """Rate of leaving the exposed class (1 / latent period)."""
        return 1.0 / self.latent_days

    @property
    def gamma(self) -> float:
        """Recovery rate (1 / infectious period)."""
        return 1.0 / self.infectious_days

    @property
    def beta(self) -> float:
        """Transmission rate implied by R0 = beta / gamma."""
        return self.R0 * self.gamma


# ----------------------------------------------------------------------------
# Deterministic SEIR
# ----------------------------------------------------------------------------


def seir_ode(p: FluParams, days: float = 365.0, seed_infectious: int = 5):
    """Integrate the deterministic SEIR system.

    Returns (t, S, E, I, R) as fractions of the population multiplied by N.
    """

    def rhs(_t, y):
        S, E, I, R = y
        new_exposed = p.beta * S * I / p.N
        return [
            -new_exposed,
            new_exposed - p.sigma * E,
            p.sigma * E - p.gamma * I,
            p.gamma * I,
        ]

    y0 = [p.N - seed_infectious, 0.0, float(seed_infectious), 0.0]
    sol = solve_ivp(
        rhs,
        (0.0, days),
        y0,
        t_eval=np.linspace(0.0, days, int(days) + 1),
        rtol=1e-9,
        atol=1e-9,
    )
    return sol.t, sol.y[0], sol.y[1], sol.y[2], sol.y[3]


def final_size(R0: float) -> float:
    """Attack rate from the final-size relation  1 - z = exp(-R0 z)."""
    if R0 <= 1.0:
        return 0.0
    return brentq(lambda z: 1.0 - z - np.exp(-R0 * z), 1e-12, 1.0 - 1e-12)


# ----------------------------------------------------------------------------
# Stochastic SEIR (Gillespie)
# ----------------------------------------------------------------------------


def seir_gillespie(p: FluParams, seed_infectious: int = 5, rng=None, max_days: float = 400.0):
    """Exact stochastic simulation of the SEIR model.

    Returns a dict with the daily incidence/prevalence series and the final size.
    """
    rng = np.random.default_rng() if rng is None else rng

    S = p.N - seed_infectious
    E = 0
    I = seed_infectious
    R = 0
    t = 0.0

    ts, Ss, Es, Is, Rs = [0.0], [S], [E], [I], [R]

    while (E + I) > 0 and t < max_days:
        a_inf = p.beta * S * I / p.N
        a_prog = p.sigma * E
        a_rec = p.gamma * I
        a_tot = a_inf + a_prog + a_rec
        if a_tot <= 0:
            break

        t += rng.exponential(1.0 / a_tot)
        u = rng.random() * a_tot
        if u < a_inf:
            S -= 1
            E += 1
        elif u < a_inf + a_prog:
            E -= 1
            I += 1
        else:
            I -= 1
            R += 1

        ts.append(t)
        Ss.append(S)
        Es.append(E)
        Is.append(I)
        Rs.append(R)

    ts = np.array(ts)
    grid = np.arange(0.0, max_days + 1.0)
    # Step interpolation onto a daily grid.
    idx = np.searchsorted(ts, grid, side="right") - 1
    idx = np.clip(idx, 0, len(ts) - 1)

    return {
        "t": grid,
        "S": np.array(Ss)[idx],
        "E": np.array(Es)[idx],
        "I": np.array(Is)[idx],
        "R": np.array(Rs)[idx],
        "final_size": R + I + E,
        "peak_I": max(Is),
        "duration": ts[-1],
    }


def extinction_probability(R0: float, seeds: int = 1, offspring: str = "geometric") -> float:
    """Branching-process extinction probability.

    The offspring distribution depends on how the infectious period is modelled:

    ``geometric``
        Exponentially distributed infectious period, i.e. the Markovian SEIR
        implemented in :func:`seir_gillespie`. Extinction probability is 1 / R0.
    ``poisson``
        Fixed infectious duration. Solves s = exp(-R0 (1 - s)).

    The result is raised to the number of independent introductions.
    """
    if R0 <= 1.0:
        return 1.0
    if offspring == "geometric":
        s = 1.0 / R0
    elif offspring == "poisson":
        s = brentq(lambda x: np.exp(-R0 * (1.0 - x)) - x, 1e-12, 1.0 - 1e-9)
    else:
        raise ValueError(f"unknown offspring distribution: {offspring!r}")
    return s**seeds
