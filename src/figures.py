"""The report's figures and the main table, from both counties' results (it only reads them).

    python3 src/figures.py      -> results/
fig1_model.png        how the model works
fig2_forecasts.png    real infections and each model's forecast, Sanilac and Huron
fig3_order.png        where the model's infections happen, and what the agents changed after reading the order
table1.csv            RMSE on the 7 fitted weeks and the 7 forecast weeks, every model
"""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "results"
INK, MUTE, GRAY = "#0b0b0b", "#52514e", "#8a8a86"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DARK, LIGHT = "#4a4a47", "#b5b4b0"                                     # Sanilac, Huron in Figure 3
plt.rcParams.update({"figure.dpi": 200, "font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#cccccc"})
COUNTIES = ("Sanilac", "Huron")
GROUPS = {"home and care homes": ["home", "care home"], "visits and gatherings": ["gathering"], "eating out": ["restaurant"],
          "stores, church, recreation": ["store", "church", "recreation"],
          "work, school, health care, car": ["work", "healthcare", "school", "car"]}       # Figure 3's groups
CHANGED = ("visits", "gatherings", "eating out", "recreation", "school", "church", "work", "stores and errands")

def load(name):
    d = ROOT / "counties" / name.lower() / "results"
    r = dict(np.load(d / "run_experiment.npz")); r.update(np.load(d / "xgb.npz")); r["diag"] = dict(np.load(d / "diagnose.npz"))
    r["population"] = json.loads((ROOT / "counties" / name.lower() / "county.json").read_text())["population"]
    return r

def rmse(w, T, a, b): return float(np.sqrt(np.mean((w[a:b] - T[a:b]) ** 2)))

def fig1(R):
    """The model in four steps."""
    fig, ax = plt.subplots(figsize=(12.5, 2.5)); ax.set_xlim(-1, 102); ax.set_ylim(4, 29); ax.axis("off")
    steps = [("Real people and places", f"Every resident ({R['Sanilac']['population']:,} in Sanilac, {R['Huron']['population']:,} in "
              "Huron) from census records, in real homes, jobs, schools, stores and clinics"),
             ("Days written by an LLM", "For every resident, a language model writes 15 days: for fall 2020, and again "
              "after reading Michigan's November 18 order"),
             ("Simulation", "Every half hour, people in the same place can infect each other at that place's measured "
              "risk; people from elsewhere are as infectious as Michigan's"),
             ("Fit and forecast", "One number fitted to the cases of Sep 16 - Nov 3, then a forecast of Nov 4 - Dec 22, "
              "against SEIR and XGBoost")]
    w, gap = 21.8, 4.4
    for i, (title, text) in enumerate(steps):
        x = 0.5 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 5.5), w, 22.5, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc="#fdf0ea" if i == 1 else "#f4f4f2", ec=ORANGE if i == 1 else "#cfcfcb", lw=1.2))
        ax.text(x + w / 2, 25.5, title, ha="center", va="top", fontsize=10.8, weight="bold", color=INK)
        ax.text(x + w / 2, 21.3, _wrap(text, 29), ha="center", va="top", fontsize=9.2, color=MUTE, linespacing=1.35)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.6, 16.5), xytext=(x + w + 0.6, 16.5),
                        arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.6, mutation_scale=14))
    fig.savefig(OUT / "fig1_model.png", bbox_inches="tight"); plt.close(fig)

def _wrap(text, width):
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width: lines.append(line); line = word
        else: line = f"{line} {word}".strip()
    return "\n".join(lines + [line])

def fig2(R):
    """Real infections and each forecast."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, name in zip(axes, COUNTIES):
        r = R[name]; T = r["target"]; t = np.arange(len(T)); F = int(r["fit_weeks"]); mw = int(r["mandate_week"])
        lab = [f"{int(str(d)[5:7])}/{int(str(d)[8:10])}" for d in r["dates"]]
        ax.grid(axis="y", color="#ececec", lw=.8); ax.set_axisbelow(True)
        ax.axvspan(-0.5, F - 0.5, color="#f2f2f2", lw=0, zorder=0)
        lo, hi = np.percentile(r["pol"], [2.5, 97.5], 0)
        ax.fill_between(t, lo, hi, color=ORANGE, alpha=.13, lw=0)
        ax.plot(t, r["xgb"], color=AQUA, lw=2, label="XGBoost")
        ax.plot(t, r["sir"], color=GRAY, lw=2, ls=(0, (5, 2)), label="SEIR")
        ax.plot(t, r["sir_order"], color=GRAY, lw=1.6, ls=":", label="SEIR told the order")
        ax.plot(t, r["base"].mean(0), color=BLUE, lw=2, label="agent model, no order")
        ax.plot(t, r["pol"].mean(0), color=ORANGE, lw=2.6, label="agent model, with the order")
        ax.plot(t, T, "-o", color=INK, lw=2.4, ms=5, zorder=5, label="real infections", markeredgecolor="white", markeredgewidth=.8)
        ax.set_ylim(0, max(T.max(), hi.max()) * 1.12); top = ax.get_ylim()[1]
        ax.axvline(mw - 0.5, color=INK, lw=1, ls=":")
        ax.text((F - 1) / 2, top * 0.97, "fitted", ha="center", va="top", fontsize=9.5, color=MUTE)
        ax.text(mw - 0.4, top * 0.97, "order", ha="left", va="top", fontsize=9.5, color=INK)
        ax.set_xticks(t[::2]); ax.set_xticklabels(lab[::2], fontsize=9)
        ax.set(xlabel="week the cases were reported (2020)", ylabel="infections per week")
        ax.set_title(name, fontsize=12.5, loc="left", color=INK, pad=8)
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(x) for x in ("real infections", "agent model, with the order", "agent model, no order", "SEIR",
                                  "SEIR told the order", "XGBoost")]
    axes[0].legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=9.2,
                   loc="upper left", bbox_to_anchor=(0.0, 0.92))
    fig.tight_layout(); fig.savefig(OUT / "fig2_forecasts.png", bbox_inches="tight"); plt.close(fig)

def fig3(R):
    """Where the model's infections happen (fall schedules, the forecast weeks), and how the agents' hours in each kind
    of place changed after they read the order (healthy residents, an average day of the week)."""
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(width_ratios=[1, 1.1]))
    y = np.arange(len(GROUPS))[::-1]
    for k, (name, col) in enumerate(zip(COUNTIES, (DARK, LIGHT))):
        d = R[name]["diag"]; S = list(d["settings"]); sw = int(R[name]["fit_weeks"])
        base = d["weekly_by_setting_base"][sw:].sum(0); share = base / base.sum() * 100
        v = [sum(share[S.index(m)] for m in ms) for ms in GROUPS.values()]
        ax[0].barh(y + (0.2 if k == 0 else -0.2), v, 0.38, color=col, label=name)
        for yi, vi in zip(y, v): ax[0].text(vi + 0.6, yi + (0.2 if k == 0 else -0.2), f"{vi:.0f}%", va="center", fontsize=8.8, color=INK)
    ax[0].set_yticks(y); ax[0].set_yticklabels(GROUPS.keys())
    ax[0].set_xlabel("share of the model's infections, Nov 4 - Dec 22, no order")
    ax[0].set_title("Where infections happen", loc="left", fontsize=11.5)
    ax[0].set_xlim(0, max(ax[0].get_xlim()[1], 45))
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    y = np.arange(len(CHANGED))[::-1]
    for k, (name, col) in enumerate(zip(COUNTIES, (DARK, LIGHT))):
        d = R[name]["diag"]; places = [str(p) for p in d["hours_places"]]
        c = [(d["hours_nov18"][places.index(p)] / d["hours_fall"][places.index(p)] - 1) * 100 for p in CHANGED]
        ax[1].barh(y + (0.2 if k == 0 else -0.2), c, 0.38, color=col, label=name)
        for yi, ci in zip(y, c):
            ax[1].text(ci + (1 if ci >= 0 else -1), yi + (0.2 if k == 0 else -0.2), ("0%" if abs(ci) < 0.5 else f"{ci:+.0f}%"), va="center",
                       ha="left" if ci >= 0 else "right", fontsize=8.8, color=INK)
    ax[1].axvline(0, color="#999999", lw=0.8)
    ax[1].set_yticks(y); ax[1].set_yticklabels(CHANGED)
    ax[1].set_xlim(-60, 25)
    ax[1].set_xlabel("change in hours a day after reading the order")
    ax[1].set_title("What the agents changed", loc="left", fontsize=11.5)
    fig.tight_layout(); fig.savefig(OUT / "fig3_order.png", bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    R = {n: load(n) for n in COUNTIES}
    fig1(R); fig2(R); fig3(R)
    rows = [("agent model, Nov 18 schedules", None), ("agent model, fall schedules throughout", None), ("SEIR", "sir"),
            ("XGBoost", "xgb"), ("reference: SEIR told the order (18% cut)", "sir_order")]
    with open(OUT / "table1.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model"] + [f"{n} {p}" for n in R for p in ("fitted 7 weeks", "forecast 7 weeks")])
        for lab, key in rows:
            vals = []
            for n, r in R.items():
                T, F = r["target"], int(r["fit_weeks"])
                m = r[key] if key else (r["pol"] if "Nov 18" in lab else r["base"]).mean(0)
                assert not np.isnan(m[F:]).any(), f"{n}: stale results (fit weeks differ between files) - rerun"
                vals += ["" if key == "xgb" else round(rmse(m, T, 0, F)), round(rmse(m, T, F, len(T)))]
            w.writerow([lab] + vals)
    print(open(OUT / "table1.csv").read())
