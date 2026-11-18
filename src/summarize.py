"""Every result in one readable file, written from the result files (nothing typed by hand).

    python3 src/summarize.py      -> results/RESULTS.md
The main numbers come from each county's run_experiment.npz, xgb.npz and diagnose.npz; each check's own output is
copied as it is.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COUNTIES = ("Sanilac", "Huron")
CHECKS = (("check_start", "Who and how many are infected at the start (only the multiplier refitted)"),
          ("check_seir_params", "SEIR with all four of its numbers fitted"),
          ("check_place_split", "Separate risks for homes and for everywhere else"),
          ("check_sar", "Each place's attack rate at the fitted multiplier"),
          ("check_fit_scale", "Fitting on a log scale instead of least squares on weekly infections"))

def rmse(w, T, a, b): return float(np.sqrt(np.mean((w[a:b] - T[a:b]) ** 2)))

def load(name):
    d = ROOT / "counties" / name.lower() / "results"
    r = dict(np.load(d / "run_experiment.npz")); r["xgb"] = np.load(d / "xgb.npz")["xgb"]
    r["diag"] = dict(np.load(d / "diagnose.npz")); r["dir"] = d
    return r

def main():
    R = {n: load(n) for n in COUNTIES}
    out = ["# Results", "",
           "Written by `src/summarize.py` from the result files; `results/run_all.log` records when they were made, "
           "the code version and the checksums of the inputs.", "",
           "Infections per week = reported cases (NYT) / detection rate (CDC Michigan serosurvey). Every model is fitted to "
           "the 9 weeks before Michigan's Nov 18, 2020 order (reported Sep 16 - Nov 17) and forecasts the 5 weeks after "
           "(Nov 18 - Dec 22). The agent model's forecast is the mean of its runs (100 per version, paired by seed; runs "
           "whose outbreak died out before the last fitted week are dropped).", "",
           "## Forecast error (RMSE, infections per week)", "",
           "| model | " + " | ".join(f"{n}, 9 fitted weeks | {n}, 5 predicted weeks" for n in COUNTIES) + " |",
           "|---|" + "---|---|" * len(COUNTIES)]
    rows = (("agent model, Nov 18 schedules", "pol"), ("agent model, fall schedules throughout", "base"), ("SEIR", "sir"),
            ("XGBoost", "xgb"), ("reference: SEIR told the order (18% cut)", "sir_order"))
    for lab, k in rows:
        cells = []
        for r in R.values():
            T, F, NW = r["target"], int(r["fit_weeks"]), len(r["target"])
            w = r[k].mean(0) if k in ("base", "pol") else r[k]
            cells += ["-" if k == "xgb" else f"{rmse(w, T, 0, F):.0f}", f"{rmse(w, T, F, NW):.0f}"]
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    out += ["", "## From the data, fitted, and the order's effect", "",
            "| | " + " | ".join(COUNTIES) + " |", "|---|" + "---|" * len(COUNTIES)]
    def row(lab, f): out.append(f"| {lab} | " + " | ".join(f(r) for r in R.values()) + " |")
    row("from the data, both models: share already immune", lambda r: f"{float(r['immune']):.2%}")
    row("from the data, both models: infected at the start", lambda r: f"{int(r['seeds'])}")
    row("SEIR, fitted: transmission rate per day (R0)",
        lambda r: f"{float(r['beta']):.4f} ({float(r['beta']) * float(r['infectious']):.2f})")
    row("agent model, fitted: multiplier on every place's risk", lambda r: f"{float(r['kappa']):.4f}")
    row("agent model: runs kept (outbreak still going in the last fitted week)",
        lambda r: f"{r['base'].shape[0]} of {int(r['n_runs'])}")
    def lower(r):
        F = int(r["fit_weeks"]); b, p = r["base"][:, F:].sum(1), r["pol"][:, F:].sum(1); on = b > 0
        return f"{float(r['order_effect']):+.1%} (lower in {np.mean(p[on] < b[on]):.0%} of the kept runs)"
    row("effect of the order on infections over the 5 predicted weeks: agent model, Nov 18 schedules", lower)
    row("the same for SEIR told an 18% cut in transmission", lambda r: f"{float(r['seir_order_effect']):+.1%}")
    row("XGBoost: tree depth, trees (chosen by validation)",
        lambda r: ", ".join(str(int(np.load(r["dir"] / "xgb.npz")[k])) for k in ("depth", "trees")))
    out += ["", "## Weekly infections: real and forecast", ""]
    for n, r in R.items():
        out += [f"{n} (weeks by the date cases were reported):", "",
                "| week | " + " | ".join(str(d)[5:] for d in r["dates"]) + " |", "|---|" + "---|" * len(r["dates"])]
        for lab, w in (("real", r["target"]), ("agent model, Nov 18 schedules", r["pol"].mean(0)),
                       ("agent model, fall schedules throughout", r["base"].mean(0)), ("SEIR", r["sir"]), ("XGBoost", r["xgb"]),
                       ("SEIR told the order", r["sir_order"])):
            out.append(f"| {lab} | " + " | ".join("" if np.isnan(x) else f"{x:.0f}" for x in w) + " |")
        out.append("")
    out += ["## Inside the agent model (no change unless stated; `diagnose.txt` has the full tables)", ""]
    for n, r in R.items():
        d = r["diag"]; S = list(d["settings"])
        sh = d["weekly_by_setting_base"].sum(0); sh = sh / sh.sum()
        out.append(f"- {n}, where infections happen: " + ", ".join(f"{s} {v:.1%}" for s, v in sorted(zip(S, sh), key=lambda x: -x[1])))
        out.append(f"- {n}, hours per day, healthy residents, fall 2020 -> after the order (school: high school and college students get their weekday without school): " +
                   ", ".join(f"{p} {a:.2f} -> {b:.2f} ({b / a - 1:+.0%})"
                             for p, a, b in zip(d["hours_places"], d["hours_fall"], d["hours_nov18"])))
    out.append("")
    out += ["## Checks", "", "Each check changes one thing and keeps everything else as in the main run.", ""]
    for name, title in CHECKS:
        out += [f"### {title} (`src/{name}.py`)", ""]
        for n, r in R.items():
            f = r["dir"] / f"{name}.txt"
            out += ["```", f.read_text().rstrip() if f.exists() else f"{n}: not run", "```", ""]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "RESULTS.md").write_text("\n".join(out) + "\n")
    print("->", ROOT / "results" / "RESULTS.md")

if __name__ == "__main__":
    main()
