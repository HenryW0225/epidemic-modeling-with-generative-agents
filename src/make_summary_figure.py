"""Headline figure. Reads cached results, so it replots instantly."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sir import final_size

ROOT = Path(__file__).resolve().parent.parent
CACHE, FIGDIR = ROOT / "results", ROOT / "figures"

meta = np.load(CACHE / "meta.npz")
N, DAYS, REPS = int(meta["N"]), int(meta["DAYS"]), int(meta["REPS"])
R0_1, R0_2 = float(meta["r0_1"]), float(meta["r0_2"])
seir_t, seir_I = meta["seir_t"], meta["seir_I"]


def load(tag):
    z = np.load(CACHE / f"{tag}.npz")
    out = {}
    for k in z.files:
        cond, key = k.split("__")
        out.setdefault(cond, {})[key] = z[k]
    return out


s1, s2 = load("scenario1"), load("scenario2")

S1 = [("none", "No feedback", "#c1432f"),
      ("symptoms", "Own symptoms only", "#d4a017"),
      ("local", "Local case counts", "#3b6ea5")]
S2 = [("nopolicy", "No policy", "#c1432f"),
      ("voluntary", "Voluntary distancing", "#d4a017"),
      ("lockdown", "Mandatory lockdown", "#3b6ea5"),
      ("both", "Lockdown + voluntary", "#4a8a5e")]

plt.rcParams.update({
    "figure.dpi": 140, "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.22, "grid.linewidth": 0.5,
})

fig = plt.figure(figsize=(13.5, 7.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.85], hspace=0.42, wspace=0.2)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
t = np.arange(DAYS)


def curves(ax, res, conds, title, seir=False):
    if seir:
        ax.plot(seir_t[:DAYS], seir_I[:DAYS], color="#1a1a1a", lw=2.0, ls="--",
                label="classical SEIR, same $R_0$", zorder=5)
    for key, lbl, c in conds:
        m = res[key]["major"].astype(bool)
        mat = res[key]["prev"][m]
        ax.plot(t, mat.mean(0), color=c, lw=2.2, label=lbl)
        lo, hi = np.percentile(mat, [25, 75], axis=0)
        ax.fill_between(t, lo, hi, color=c, alpha=0.12, lw=0)
    ax.set(xlabel="day", ylabel="people infectious", xlim=(0, 120), title=title)
    ax.legend(frameon=False, fontsize=8.2)


curves(axA, s1, S1, f"A.  Scenario 1: what the agent can perceive\nseasonal flu, $R_0$={R0_1:.2f}", seir=True)
curves(axB, s2, S2, f"B.  Scenario 2: policy\nnovel virus, $R_0$={R0_2:.2f}")


def attack(ax, res, conds, title, ref=None):
    ys, los, his, cols, labs = [], [], [], [], []
    for key, lbl, c in conds:
        m = res[key]["major"].astype(bool)
        f = res[key]["finals"][m] / N
        ys.append(f.mean())
        lo, hi = np.percentile(f, [25, 75])
        los.append(f.mean() - lo)
        his.append(hi - f.mean())
        cols.append(c)
        labs.append(lbl)
    y = np.arange(len(ys))[::-1]
    ax.barh(y, ys, xerr=[los, his], color=cols, alpha=0.78, height=0.62,
            error_kw=dict(lw=1.1, capsize=3, ecolor="#555555"))
    for yi, v, h in zip(y, ys, his):
        ax.text(v + h + 0.018, yi, f"{v:.0%}", va="center", fontsize=9, fontweight="medium")
    if ref is not None:
        ax.axvline(ref, color="#1a1a1a", ls="--", lw=1.5,
                   label=f"classical SIR: {ref:.0%}")
        ax.legend(frameon=False, fontsize=8.2, loc="lower right")
    ax.set(yticks=y, yticklabels=labs, xlabel="share of the town ultimately infected",
           xlim=(0, 0.72), title=title)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", alpha=0)


attack(axC, s1, S1, "C.  Attack rate, Scenario 1", ref=final_size(R0_1))
attack(axD, s2, S2, "D.  Attack rate, Scenario 2")

fig.suptitle(
    f"Schedule-driven generative-agent epidemic model vs the classical baseline"
    f"   ·   N={N}, {REPS} replicates, conditioned on take-off",
    fontsize=11.5, y=0.985)
fig.savefig(FIGDIR / "fig6_summary.png", bbox_inches="tight")
print("wrote", FIGDIR / "fig6_summary.png")
