"""Run Scenario 1 and Scenario 2 and compare against the compartmental baseline.

Scenario 1  varies what the agent is allowed to perceive (no feedback /
            own symptoms / local case counts) at seasonal-influenza R0.
Scenario 2  varies policy (none / mandatory lockdown / voluntary distancing /
            both) for a novel virus at pandemic R0.

All conditions share one synthetic population and a matched set of epidemic
seeds, so differences between curves come from behaviour, not from redrawing
the town or the index cases.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from abm import (
    DiseaseParams,
    Policy,
    build_population,
    calibrate_kappa,
    load_bank,
    measure_R0,
    simulate,
)
from sir import FluParams, final_size, seir_ode

FIGDIR = Path(__file__).resolve().parent.parent / "figures"
FIGDIR.mkdir(exist_ok=True)
CACHE = Path(__file__).resolve().parent.parent / "results"
CACHE.mkdir(exist_ok=True)


def save(tag, res):
    """Persist the raw per-replicate arrays so figures can be redrawn for free."""
    flat = {}
    for cond, r in res.items():
        for key in ("finals", "major", "prev", "out_of_home", "ooh_sympt", "ooh_well",
                    "peaks", "peak_days", "lockdown"):
            flat[f"{cond}__{key}"] = np.asarray(r[key])
    np.savez_compressed(CACHE / f"{tag}.npz", **flat)

N = 500
DAYS = 200
SEEDS = 10
REPS = 100
MAJOR = 0.05 * N   # a run "took off" if >5% were ultimately infected

COL = {
    "none": "#c1432f",
    "symptoms": "#d4a017",
    "local": "#3b6ea5",
    "nopolicy": "#c1432f",
    "lockdown": "#3b6ea5",
    "voluntary": "#d4a017",
    "both": "#4a8a5e",
    "det": "#1a1a1a",
}

plt.rcParams.update({
    "figure.dpi": 130, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})


def run_condition(pop, bank, dp, pol, reps=REPS, days=DAYS):
    out = [simulate(pop, bank, dp, pol, days=days, seeds=SEEDS,
                    rng=np.random.default_rng(1000 + i)) for i in range(reps)]
    finals = np.array([r.final_size for r in out])
    major = finals > MAJOR
    return {
        "runs": out,
        "finals": finals,
        "major": major,
        "prev": np.vstack([r.prevalence for r in out]),
        "out_of_home": np.vstack([r.out_of_home_frac for r in out]),
        "ooh_sympt": np.vstack([r.out_of_home_sympt for r in out]),
        "ooh_well": np.vstack([r.out_of_home_well for r in out]),
        "peaks": np.array([r.peak for r in out]),
        "peak_days": np.array([r.peak_day for r in out]),
        "lockdown": np.vstack([r.lockdown_active for r in out]),
    }


def band(ax, t, mat, color, label, lw=2.0):
    ax.plot(t, mat.mean(0), color=color, lw=lw, label=label)
    lo, hi = np.percentile(mat, [25, 75], axis=0)
    ax.fill_between(t, lo, hi, color=color, alpha=0.13, lw=0)


# ---------------------------------------------------------------------------
# Scenario 1
# ---------------------------------------------------------------------------


def scenario1(pop, bank, dp, matched_seir, r0_meas):
    conds = [
        ("none", "No feedback"),
        ("symptoms", "Own symptoms only"),
        ("local", "Local case counts"),
    ]
    res = {k: run_condition(pop, bank, dp, Policy(feedback=k)) for k, _ in conds}

    t = np.arange(DAYS)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.7))

    t_det, _, _, I_det, _ = matched_seir
    ax[0].plot(t_det[:DAYS], I_det[:DAYS], color=COL["det"], lw=2.2, ls="--",
               label="deterministic SEIR")
    for k, lbl in conds:
        m = res[k]["major"]
        band(ax[0], t, res[k]["prev"][m], COL[k], f"{lbl}  (n={m.sum()})")
    ax[0].set(xlabel="day", ylabel="infectious", title="Prevalence (major outbreaks only)")
    ax[0].legend(frameon=False, fontsize=7.5)

    # Truncate once too few symptomatic agents remain for the mean to be stable.
    n_sym = np.nanmean(np.vstack([res[k]["prev"][res[k]["major"]].mean(0) for k, _ in conds]), axis=0)
    cut = int(np.argmax(n_sym < 3)) if (n_sym < 3).any() else DAYS
    cut = max(cut, 60)
    for k, lbl in conds:
        m = res[k]["major"]
        with np.errstate(invalid="ignore"):
            ax[1].plot(t[:cut], np.nanmean(res[k]["ooh_sympt"][m], axis=0)[:cut],
                       color=COL[k], lw=2, label=f"{lbl}, symptomatic")
            ax[1].plot(t[:cut], np.nanmean(res[k]["ooh_well"][m], axis=0)[:cut],
                       color=COL[k], lw=1.2, ls=":", alpha=0.8)
    ax[1].set(xlabel="day", ylabel="fraction of slots outside home", ylim=(0, 0.5), xlim=(0, cut),
              title="Behaviour: symptomatic (solid) vs well (dotted)")
    ax[1].legend(frameon=False, fontsize=7.5)

    pos = np.arange(len(conds))
    for i, (k, lbl) in enumerate(conds):
        f = res[k]["finals"][res[k]["major"]] / N
        ax[2].boxplot(f, positions=[i], widths=0.55, patch_artist=True,
                      boxprops=dict(facecolor=COL[k], alpha=0.5, lw=0.8),
                      medianprops=dict(color="black", lw=1.4),
                      flierprops=dict(marker=".", ms=3, alpha=0.5))
    ax[2].axhline(final_size(r0_meas), color=COL["det"], ls="--", lw=1.5,
                  label=f"SIR final size, $R_0$={r0_meas:.2f}")
    ax[2].set(xticks=pos, xticklabels=["none", "symptoms", "local"],
              ylabel="final size (fraction of N)", title="Attack rate")
    ax[2].legend(frameon=False, fontsize=7.5)

    fig.suptitle(
        f"Scenario 1: what the agent is allowed to perceive, seasonal influenza "
        f"(measured $R_0$={r0_meas:.2f}, N={N}, {REPS} replicates)", fontsize=10, y=1.04)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig4_scenario1_feedback.png", bbox_inches="tight")
    plt.close(fig)

    print("\n--- Scenario 1 ---")
    print(f"{'condition':<12} {'major':>7} {'final|maj':>10} {'peak|maj':>9} {'peak day':>9} {'away':>7}")
    for k, lbl in conds:
        r = res[k]
        m = r["major"]
        print(f"{k:<12} {m.sum():>3}/{REPS:<3} {r['finals'][m].mean()/N:>9.1%} "
              f"{r['peaks'][m].mean():>9.1f} {r['peak_days'][m].mean():>9.0f} "
              f"{r['out_of_home'][m].mean():>7.3f}")
    return res


# ---------------------------------------------------------------------------
# Scenario 2
# ---------------------------------------------------------------------------


def scenario2(pop, bank, dp2, r0_meas):
    # All four arms hold the behavioural baseline fixed at symptom-driven
    # self-isolation and vary only policy. Using "local" feedback here would
    # confound the test: agents would already have switched to their
    # high-prevalence schedules, which drop most discretionary activity, so a
    # voluntary recommendation would have almost nothing left to act on.
    base = "symptoms"
    conds = [
        ("nopolicy", "No policy", Policy(feedback=base)),
        ("lockdown", "Mandatory lockdown", Policy(feedback=base, lockdown_trigger=0.02, lockdown_days=60)),
        ("voluntary", "Voluntary distancing", Policy(feedback=base, voluntary=True)),
        ("both", "Lockdown + voluntary", Policy(feedback=base, lockdown_trigger=0.02,
                                                lockdown_days=60, voluntary=True)),
    ]
    res = {k: run_condition(pop, bank, dp2, p) for k, _, p in conds}

    t = np.arange(DAYS)
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.7))

    lk = res["lockdown"]["lockdown"][res["lockdown"]["major"]].mean(0)
    on = np.flatnonzero(lk > 0.5)
    if on.size:
        for a in ax[:2]:
            a.axvspan(on[0], on[-1], color="#999999", alpha=0.13, lw=0)

    for k, lbl, _ in conds:
        m = res[k]["major"]
        band(ax[0], t, res[k]["prev"][m], COL[k], f"{lbl}  (n={m.sum()})")
    ax[0].set(xlabel="day", ylabel="infectious", title="Prevalence (shaded = typical lockdown window)")
    ax[0].legend(frameon=False, fontsize=7.5)

    for k, lbl, _ in conds:
        m = res[k]["major"]
        band(ax[1], t, res[k]["out_of_home"][m], COL[k], lbl)
    ax[1].set(xlabel="day", ylabel="fraction of slots outside home", ylim=(0, 0.5),
              title="Behaviour: population mean")
    ax[1].legend(frameon=False, fontsize=7.5)

    for i, (k, lbl, _) in enumerate(conds):
        f = res[k]["finals"][res[k]["major"]] / N
        ax[2].boxplot(f, positions=[i], widths=0.55, patch_artist=True,
                      boxprops=dict(facecolor=COL[k], alpha=0.5, lw=0.8),
                      medianprops=dict(color="black", lw=1.4),
                      flierprops=dict(marker=".", ms=3, alpha=0.5))
    ax[2].set(xticks=np.arange(len(conds)),
              xticklabels=["none", "lockdown", "voluntary", "both"],
              ylabel="final size (fraction of N)", title="Attack rate")

    fig.suptitle(
        f"Scenario 2: novel virus (measured $R_0$={r0_meas:.2f}), mandatory vs voluntary policy "
        f"(N={N}, {REPS} replicates)",
        fontsize=10, y=1.04)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig5_scenario2_policy.png", bbox_inches="tight")
    plt.close(fig)

    print("\n--- Scenario 2 ---")
    print(f"{'condition':<12} {'major':>7} {'final|maj':>10} {'peak|maj':>9} {'peak day':>9} {'away':>7}")
    for k, lbl, _ in conds:
        r = res[k]
        m = r["major"]
        print(f"{k:<12} {m.sum():>3}/{REPS:<3} {r['finals'][m].mean()/N:>9.1%} "
              f"{r['peaks'][m].mean():>9.1f} {r['peak_days'][m].mean():>9.0f} "
              f"{r['out_of_home'][m].mean():>7.3f}")
    return res


if __name__ == "__main__":
    import time

    t0 = time.time()
    bank = load_bank()
    pop = build_population(N, np.random.default_rng(42))

    # Match the compartmental model to the ABM's natural history so the overlay
    # is a like-for-like comparison: 1 day latent, 6 days infectious.
    fp = FluParams(R0=1.28, latent_days=1.0, infectious_days=6.0, N=N)
    matched_seir = seir_ode(fp, days=DAYS + 1, seed_infectious=SEEDS)

    rng = np.random.default_rng(3)
    k1 = calibrate_kappa(pop, bank, DiseaseParams(), target_R0=1.28, rng=rng)
    dp1 = DiseaseParams(kappa=k1)
    r0_1 = measure_R0(pop, bank, dp1, rng, 2000)
    print(f"Scenario 1 calibration: kappa={k1:.6f}, measured R0={r0_1:.3f}")

    k2 = calibrate_kappa(pop, bank, DiseaseParams(), target_R0=2.50, rng=rng)
    dp2 = DiseaseParams(kappa=k2)
    r0_2 = measure_R0(pop, bank, dp2, rng, 2000)
    print(f"Scenario 2 calibration: kappa={k2:.6f}, measured R0={r0_2:.3f}")

    r1 = scenario1(pop, bank, dp1, matched_seir, r0_1)
    save('scenario1', r1)
    r2 = scenario2(pop, bank, dp2, r0_2)
    save('scenario2', r2)
    np.savez(CACHE / 'meta.npz', r0_1=r0_1, r0_2=r0_2, N=N, DAYS=DAYS, REPS=REPS,
             seir_t=matched_seir[0], seir_I=matched_seir[3])
    print(f"\ntotal {time.time() - t0:.0f}s; figures in {FIGDIR}")
