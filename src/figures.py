"""The figures and the main table, from both counties' results (it only reads them).

    python3 src/figures.py      -> results/
fig1_forecasts.png         real infections and each model's forecast, Sanilac and Huron
fig2_order_sanilac.png     hours in each place before and after the order, and where infections happen
fig2_order_huron.png       the same for Huron
table1.csv                 RMSE on the 9 fitted weeks and the 5 forecast weeks, every model
"""
import csv
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "results"
INK, MUTE, GRAY = "#0b0b0b", "#52514e", "#8a8a86"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"figure.dpi": 200, "font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#cccccc"})
COUNTIES = ("Sanilac", "Huron")
GROUPS = {"home": ["home", "care home"], "gatherings": ["gathering", "church"], "shops": ["shop"],   # Figure 2's groups
          "work, school, other": ["work", "healthcare", "school", "car"]}

def load(name):
    d = ROOT / "counties" / name.lower() / "results"
    r = dict(np.load(d / "run_experiment.npz")); r.update(np.load(d / "xgb.npz")); r["diag"] = dict(np.load(d / "diagnose.npz"))
    return r

def rmse(w, T, a, b): return float(np.sqrt(np.mean((w[a:b] - T[a:b]) ** 2)))

def fig1(R):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, name in zip(axes, COUNTIES):
        r = R[name]; T = r["target"]; t = np.arange(len(T)); F = int(r["fit_weeks"])
        lab = [str(d)[5:] for d in r["dates"]]
        ax.grid(axis="y", color="#ececec", lw=.8); ax.set_axisbelow(True)
        ax.axvspan(-0.5, F - 0.5, color="#f2f2f2", lw=0, zorder=0)
        lo, hi = np.percentile(r["pol"], [2.5, 97.5], 0)
        ax.fill_between(t, lo, hi, color=ORANGE, alpha=.15, lw=0)
        ax.plot(t, r["sir"], color=GRAY, lw=2, ls=(0, (5, 2)), label="SEIR")
        ax.plot(t, r["xgb"], color=AQUA, lw=2, label="XGBoost")
        ax.plot(t, r["sir_order"], color=GRAY, lw=1.6, ls=":", label="SEIR told the order")
        ax.plot(t, r["base"].mean(0), color=BLUE, lw=2, label="agent")
        ax.plot(t, r["pol"].mean(0), color=ORANGE, lw=2.2, label="agent + order")
        ax.plot(t, T, "-o", color=INK, lw=2.4, ms=5, zorder=5, label="real", markeredgecolor="white", markeredgewidth=.8)
        ax.set_ylim(bottom=0); top = ax.get_ylim()[1]
        ax.axvline(F - 0.5, color=INK, lw=1, ls=":")
        ax.text((F - 1) / 2, top * 0.98, "fitted", ha="center", va="top", fontsize=9.5, color=MUTE)
        ax.text(F - 0.38, top * 0.98, "order", ha="left", va="top", fontsize=9.5, color=INK)
        ax.set(ylabel="infections per week", xlabel="week reported")
        ax.set_xticks(t[::2]); ax.set_xticklabels(lab[::2], fontsize=9)
        ax.set_title(name, fontsize=12.5, loc="left", color=INK, pad=8)
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(x) for x in ("real", "agent + order", "agent", "SEIR", "XGBoost", "SEIR told the order")]
    axes[0].legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=9.5,
                   loc="upper left", bbox_to_anchor=(0.0, 0.92))
    fig.tight_layout(); fig.savefig(OUT / "fig1_forecasts.png", bbox_inches="tight"); plt.close(fig)

def fig2(R, name, path):
    r = R[name]; d = r["diag"]; S = list(d["settings"])
    sw = int(r["fit_weeks"])                                        # the 5 predicted weeks, as everywhere
    hrs = dict(fall=dict(zip((1, 2, 3, 5), d["hours_fall"])), nov18=dict(zip((1, 2, 3, 5), d["hours_nov18"])))   # work, school, shops, out
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
    names = {5: "out with others", 3: "shops and errands", 1: "work", 2: "school"}
    y = np.arange(4)[::-1]
    for i, (L, lab) in enumerate(names.items()):
        a, b = hrs["fall"][L], hrs["nov18"][L]
        ax[0].barh(y[i] + 0.2, a, 0.38, color="#c9c9c9"); ax[0].barh(y[i] - 0.2, b, 0.38, color=ORANGE)
        ax[0].text(max(a, b) + 0.05, y[i], f"{b / a - 1:+.0%}", va="center", fontsize=9.5, color=INK)
    ax[0].set_yticks(y); ax[0].set_yticklabels(names.values())
    ax[0].set_xlabel("hours per day, healthy residents (average day of the week)")
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color="#c9c9c9", label="fall 2020"), Patch(color=ORANGE, label="after the Nov 18 order")],
                 frameon=False, fontsize=9, loc="lower right"); ax[0].set_title("Hours per day in each place", loc="left", fontsize=11.5)
    base = d["weekly_by_setting_base"][sw:].sum(0); pol = d["weekly_by_setting_pol"][sw:].sum(0)
    groups = GROUPS
    yb = np.arange(len(groups))[::-1]
    for i, (g, members) in enumerate(groups.items()):
        a = sum(base[S.index(m)] for m in members); b = sum(pol[S.index(m)] for m in members)
        ax[1].barh(yb[i] + 0.2, a, 0.38, color="#c9c9c9"); ax[1].barh(yb[i] - 0.2, b, 0.38, color=ORANGE)
        ax[1].text(max(a, b) * 1.02 + 5, yb[i], f"{b - a:+.0f}", va="center", fontsize=9.5, color=INK)
    ax[1].set_yticks(yb); ax[1].set_yticklabels(groups.keys())
    import datetime as dt
    d0 = dt.date.fromisoformat(str(r["dates"][sw])); d1 = dt.date.fromisoformat(str(r["dates"][-1])) + dt.timedelta(6)
    ax[1].set_xlabel(f"infections reported {d0:%b %-d} - {d1:%b %-d} (average run)")
    ax[1].legend(handles=[Patch(color="#c9c9c9", label="no change"), Patch(color=ORANGE, label="Nov 18 schedules")],
                 frameon=False, fontsize=9, loc="lower right")
    ax[1].set_title("Infections by place", loc="left", fontsize=11.5)
    fig.suptitle(name, x=0.01, ha="left", fontsize=12.5); fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    R = {n: load(n) for n in COUNTIES}
    fig1(R)
    for n in R: fig2(R, n, OUT / f"fig2_order_{n.lower()}.png")
    rows = [("agent model, Nov 18 schedules", None), ("agent model, fall schedules throughout", None), ("SEIR", "sir"),
            ("XGBoost", "xgb"), ("reference: SEIR told the order (18% cut)", "sir_order")]
    with open(OUT / "table1.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model"] + [f"{n} {p}" for n in R for p in ("fitted 9 weeks", "forecast 5 weeks")])
        for lab, key in rows:
            vals = []
            for n, r in R.items():
                T, F = r["target"], int(r["fit_weeks"])
                m = r[key] if key else (r["pol"] if "Nov 18" in lab else r["base"]).mean(0)
                assert not np.isnan(m[F:]).any(), f"{n}: stale results (fit weeks differ between files) - rerun"
                vals += ["" if key == "xgb" else round(rmse(m, T, 0, F)), round(rmse(m, T, F, len(T)))]
            w.writerow([lab] + vals)
    print(open(OUT / "table1.csv").read())
