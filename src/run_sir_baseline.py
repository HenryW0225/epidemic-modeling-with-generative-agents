"""Produce the compartmental baseline figures (Objective 2, comparison arm)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sir import (
    FluParams,
    extinction_probability,
    final_size,
    seir_gillespie,
    seir_ode,
)

FIGDIR = Path(__file__).resolve().parent.parent / "figures"
FIGDIR.mkdir(exist_ok=True)

C = {
    "S": "#3b6ea5",
    "E": "#d4a017",
    "I": "#c1432f",
    "R": "#4a8a5e",
    "det": "#1a1a1a",
    "faint": "#b8b8b8",
}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
    }
)


def fig1_deterministic(p: FluParams) -> None:
    t, S, E, I, R = seir_ode(p, days=300, seed_infectious=5)
    z = final_size(p.R0)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))

    for series, key, label in [(S, "S", "Susceptible"), (E, "E", "Exposed"), (I, "I", "Infectious"), (R, "R", "Recovered")]:
        ax[0].plot(t, series, color=C[key], lw=1.8, label=label)
    ax[0].set(xlabel="day", ylabel="individuals", title=f"Deterministic SEIR, $R_0$={p.R0}, N={p.N}")
    ax[0].legend(frameon=False, fontsize=8)

    ax[1].plot(t, I, color=C["I"], lw=2)
    ax[1].set(xlabel="day", ylabel="infectious", title="Prevalence (detail)")
    ax[1].annotate(
        f"peak = {I.max():.0f} ({I.max()/p.N:.1%})\nday {t[I.argmax()]:.0f}\n"
        f"final size = {z:.1%} of N",
        xy=(0.97, 0.94),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cccccc", lw=0.6),
    )

    fig.suptitle(
        "Compartmental baseline: seasonal influenza parameters from the proposal",
        fontsize=10,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_sir_deterministic.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig1] peak I = {I.max():.1f} on day {t[I.argmax()]:.0f}; final size = {z:.4f}")


def fig2_stochastic(p: FluParams, n_reps: int = 300, seeds: int = 5) -> dict:
    rng = np.random.default_rng(20260923)
    runs = [seir_gillespie(p, seed_infectious=seeds, rng=rng, max_days=300) for _ in range(n_reps)]

    finals = np.array([r["final_size"] for r in runs])
    # A "major outbreak" = more than 5% of the population ultimately infected.
    threshold = 0.05 * p.N
    major = finals > threshold
    p_fizzle = 1.0 - major.mean()

    t, _, _, I_det, _ = seir_ode(p, days=300, seed_infectious=seeds)

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4))

    for r in runs:
        col = C["I"] if r["final_size"] > threshold else C["faint"]
        ax[0].plot(r["t"], r["I"], color=col, lw=0.6, alpha=0.35)
    ax[0].plot(t, I_det, color=C["det"], lw=2.2, label="deterministic SEIR")
    ax[0].set(
        xlabel="day",
        ylabel="infectious",
        xlim=(0, 300),
        title=f"{n_reps} stochastic runs, {seeds} seeds",
    )
    ax[0].legend(frameon=False, fontsize=8)

    ax[1].hist(finals / p.N, bins=40, color=C["S"], alpha=0.85)
    ax[1].axvline(final_size(p.R0), color=C["det"], lw=1.6, ls="--", label="deterministic final size")
    ax[1].set(xlabel="final size (fraction of N)", ylabel="runs", title="Bimodal outcome")
    ax[1].legend(frameon=False, fontsize=8)

    ks = np.arange(1, 21)
    theory = [extinction_probability(p.R0, int(k)) for k in ks]
    theory_pois = [extinction_probability(p.R0, int(k), offspring="poisson") for k in ks]
    empirical = []
    for k in [1, 2, 5, 10, 20]:
        sub = [seir_gillespie(p, seed_infectious=k, rng=rng, max_days=300) for _ in range(300)]
        empirical.append(1.0 - np.mean([s["final_size"] > threshold for s in sub]))

    ax[2].plot(ks, theory, color=C["det"], lw=1.8, label="theory, geometric ($1/R_0$)")
    ax[2].plot(ks, theory_pois, color=C["faint"], lw=1.5, ls="--", label="theory, Poisson offspring")
    ax[2].plot([1, 2, 5, 10, 20], empirical, "o", color=C["I"], ms=5, label="simulation")
    ax[2].set(
        xlabel="number of initial infectious seeds",
        ylabel="P(outbreak fizzles)",
        ylim=(0, 1),
        title="Fade-out probability",
    )
    ax[2].legend(frameon=False, fontsize=8)

    fig.suptitle(
        f"At $R_0$={p.R0}, most introductions die out: {p_fizzle:.0%} of runs with {seeds} seeds never take off",
        fontsize=10,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_stochastic_fadeout.png", bbox_inches="tight")
    plt.close(fig)

    stats = {
        "p_fizzle": float(p_fizzle),
        "n_major": int(major.sum()),
        "n_reps": n_reps,
        "mean_final_major": float(finals[major].mean() / p.N) if major.any() else float("nan"),
        "det_final": float(final_size(p.R0)),
        "theory_fizzle_1seed": float(extinction_probability(p.R0, 1)),
        "theory_fizzle_2seed": float(extinction_probability(p.R0, 2)),
        "theory_fizzle_5seed": float(extinction_probability(p.R0, 5)),
        "empirical_by_seed": dict(zip([1, 2, 5, 10, 20], [float(e) for e in empirical])),
    }
    print(f"[fig2] {stats}")
    return stats


def fig3_conditioning(p: FluParams, n_reps: int = 400, seed_levels=(1, 5)) -> None:
    """Mean curve with and without conditioning on take-off, at two seeding levels.

    This is the practical consequence of fade-out: if replicates are averaged
    without conditioning, the reported mean is a blend of real outbreaks and
    runs where nothing happened, and it matches neither.
    """
    threshold = 0.05 * p.N
    fig, axes = plt.subplots(1, len(seed_levels), figsize=(5.6 * len(seed_levels), 3.6), sharey=True)

    for ax, seeds in zip(np.atleast_1d(axes), seed_levels):
        rng = np.random.default_rng(7)
        runs = [seir_gillespie(p, seed_infectious=seeds, rng=rng, max_days=300) for _ in range(n_reps)]

        all_I = np.vstack([r["I"] for r in runs])
        major = [r for r in runs if r["final_size"] > threshold]
        major_I = np.vstack([r["I"] for r in major])
        t, _, _, I_det, _ = seir_ode(p, days=300, seed_infectious=seeds)

        ax.plot(t, I_det, color=C["det"], lw=2.2, label="deterministic SEIR")
        ax.plot(runs[0]["t"], all_I.mean(0), color=C["faint"], lw=2, label=f"mean of all {n_reps} runs")
        ax.plot(runs[0]["t"], major_I.mean(0), color=C["I"], lw=2,
                label=f"mean of {len(major)} major outbreaks")
        lo, hi = np.percentile(major_I, [25, 75], axis=0)
        ax.fill_between(runs[0]["t"], lo, hi, color=C["I"], alpha=0.15, lw=0)
        ax.set(
            xlabel="day",
            xlim=(0, 250),
            title=f"{seeds} seed{'s' if seeds > 1 else ''}: {100*(1-len(major)/n_reps):.0f}% fizzle",
        )
        ax.legend(frameon=False, fontsize=8)
        print(f"[fig3] seeds={seeds}: {len(major)}/{n_reps} major; "
              f"peak all={all_I.mean(0).max():.1f}, peak major={major_I.mean(0).max():.1f}, "
              f"peak det={I_det.max():.1f}")

    np.atleast_1d(axes)[0].set_ylabel("infectious")
    fig.suptitle(
        "Replicates must be conditioned on take-off before averaging",
        fontsize=10, y=1.03,
    )
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_conditioning.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = FluParams()
    print(f"beta={p.beta:.4f}/day  sigma={p.sigma:.4f}  gamma={p.gamma:.4f}")
    fig1_deterministic(p)
    fig2_stochastic(p)
    fig3_conditioning(p)
    print(f"figures written to {FIGDIR}")
