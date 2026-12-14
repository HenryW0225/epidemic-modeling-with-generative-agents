"""Every result in one readable file, written from the result files (nothing typed by hand).

    python3 src/summarize.py      -> results/RESULTS.md
The main numbers come from each county's run_experiment.npz, xgb.npz and diagnose.npz, the stability runs from
run_experiment_seeds100.npz and run_experiment_d2.npz, the old test (version 1's fit window) from
run_experiment_fit1118.npz and xgb_fit1118.npz, version 2 (without the infections from outside the county) from
run_experiment_nooutside.npz and run_experiment_nooutside_fit1118.npz, the season (tried, not kept) from
run_experiment_season.npz and run_experiment_season_fit1118.npz, the place risks from risk_values.json and risk_values_d2.json;
each check's own output is copied as it is.
"""
import json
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
           "Written by `src/summarize.py` from the result files; `results/box_log_2026-11-24.txt` and "
           "`results/box_log_v3_2026-11-25.txt` (version 3, the results of record) and `results/run_all.log` (version 2 "
           "and XGBoost) record when they were made, the code version and the checksums of the inputs.", "",
           "Infections per week = reported cases (NYT) / detection rate (CDC Michigan serosurvey). Every model is fitted to "
           "the 7 weeks reported Sep 16 - Nov 3, 2020, and forecasts the 7 weeks Nov 4 - Dec 22; Michigan's order took effect "
           "on Nov 18, two weeks into the forecast. The agent model's forecast is the mean of its runs (100 per version, paired by seed; runs "
           "whose outbreak died out before the last fitted week are dropped). The people the residents meet whom we do not "
           "simulate (coworkers and classmates from outside the county, other riders, nursing staff from elsewhere) are as "
           "infectious as Michigan's people at the time (version 3, `src/outside.py`); SEIR given the same infections "
           "from outside is a reference.", "",
           "## Forecast error (RMSE, infections per week)", "",
           "| model | " + " | ".join(f"{n}, 7 fitted weeks | {n}, 7 predicted weeks" for n in COUNTIES) + " |",
           "|---|" + "---|---|" * len(COUNTIES)]
    rows = (("agent model, Nov 18 schedules", "pol"), ("agent model, fall schedules throughout", "base"), ("SEIR", "sir"),
            ("XGBoost", "xgb"), ("reference: SEIR told the order (18% cut)", "sir_order"),
            ("reference: SEIR with the same infections from outside", "sir_outside"),
            ("reference: the same, told the order", "sir_outside_order"))
    for lab, k in rows:
        cells = []
        for r in R.values():
            T, F, NW = r["target"], int(r["fit_weeks"]), len(r["target"])
            if k not in r: cells += ["-", "-"]; continue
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
    row("from the data: Michigan's share infectious on the first and last simulated day (held from the last week "
        "reported before the forecast)", lambda r: f"{r['outside_share'][0]:.3%}, {r['outside_share'][-1]:.3%}")
    row("from the schedules: infectiousness at work, at school, of an infection against a healthy person's",
        lambda r: f"{float(r['at_work']):.2f}, {float(r['at_school']):.2f}")
    row("from the places: SEIR's share of contact with people we do not simulate",
        lambda r: f"{float(r['eps']):.3f}")
    row("agent model: runs kept (outbreak still going in the last fitted week)",
        lambda r: f"{r['base'].shape[0]} of {int(r['n_runs'])}")
    def lower(r):
        F = int(r["fit_weeks"]); b, p = r["base"][:, F:].sum(1), r["pol"][:, F:].sum(1); on = b > 0
        return f"{float(r['order_effect']):+.1%} (lower in {np.mean(p[on] < b[on]):.0%} of the kept runs)"
    row("effect of the order on infections over the 7 predicted weeks: agent model, Nov 18 schedules", lower)
    row("the same for SEIR told an 18% cut in transmission", lambda r: f"{float(r['seir_order_effect']):+.1%}")
    row("XGBoost: tree depth, trees (chosen by validation)",
        lambda r: ", ".join(str(int(np.load(r["dir"] / "xgb.npz")[k])) for k in ("depth", "trees")))
    out += ["", "## Weekly infections: real and forecast", ""]
    for n, r in R.items():
        out += [f"{n} (weeks by the date cases were reported):", "",
                "| week | " + " | ".join(str(d)[5:] for d in r["dates"]) + " |", "|---|" + "---|" * len(r["dates"])]
        for lab, w in (("real", r["target"]), ("agent model, Nov 18 schedules", r["pol"].mean(0)),
                       ("agent model, fall schedules throughout", r["base"].mean(0)), ("SEIR", r["sir"]), ("XGBoost", r["xgb"]),
                       ("SEIR told the order", r["sir_order"]), ("SEIR with the same infections from outside", r["sir_outside"]),
                       ("the same, told the order", r["sir_outside_order"])):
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
    out += ["## Stability", "",
            "The whole fit and forecast repeated: with seeds 100-199 (other starting infections, coworkers, classmates, "
            "friends and the places picked each day; `run_experiment_seeds100.npz`), and with the second draw of the "
            "schedules (the same prompts, other sampling seeds; its own place risks, `risk_values_d2.json`; "
            "`run_experiment_d2.npz`).", "",
            "| | " + " | ".join(f"{n}: main run | {n}: seeds 100-199 | {n}: draw 2" for n in COUNTIES) + " |",
            "|---|" + "---|---|---|" * len(COUNTIES)]
    runs = {n: [r] + [dict(np.load(r["dir"] / f)) if (r["dir"] / f).exists() else None
                      for f in ("run_experiment_seeds100.npz", "run_experiment_d2.npz")] for n, r in R.items()}
    def stab(lab, f):
        out.append(f"| {lab} | " + " | ".join("not run" if x is None else f(x) for n in R for x in runs[n]) + " |")
    def err(k, a):
        return lambda x: f"{rmse(x[k].mean(0), x['target'], *((0, int(x['fit_weeks'])) if a == 'fit' else (int(x['fit_weeks']), len(x['target'])))):.0f}"
    stab("agent model, fitted: multiplier", lambda x: f"{float(x['kappa']):.4f}")
    stab("runs kept", lambda x: f"{x['base'].shape[0]} of {int(x['n_runs'])}")
    stab("RMSE, 7 fitted weeks", err("pol", "fit"))
    stab("RMSE, 7 predicted weeks: Nov 18 schedules", err("pol", "pred"))
    stab("RMSE, 7 predicted weeks: fall schedules throughout", err("base", "pred"))
    stab("effect of the order on infections over the 7 predicted weeks", lambda x: f"{float(x['order_effect']):+.1%}")
    out.append("")
    for n, r in R.items():
        for f, lab in (("risk_values.json", "draw 1"), ("risk_values_d2.json", "draw 2")):
            p = r["dir"] / f
            if p.exists():
                v = json.loads(p.read_text())
                out.append(f"- {n}, each place's risk per day together ({lab}, `calibrate_risk.py`): " +
                           ", ".join(f"{k} {x['rate']:.4g}" for k, x in v.items()))
    out.append("")
    def window_table(title, note, fitted, predicted, run_file, xgb_file, level="##"):
        """A results table for another test or model: every county's run_file and xgb_file, or "not run"."""
        out.extend([f"{level} {title}", "", note, "",
                    "| model | " + " | ".join(f"{n}, {fitted} fitted weeks | {n}, {predicted} predicted weeks" for n in COUNTIES) + " |",
                    "|---|" + "---|---|" * len(COUNTIES)])
        got = {}
        for n, r in R.items():
            f, g = r["dir"] / run_file, r["dir"] / xgb_file
            got[n] = dict(np.load(f)) | {"xgb": np.load(g)["xgb"]} if f.exists() and g.exists() else None
        for lab, k in rows:
            cells = []
            for x in got.values():
                if x is None: cells += ["not run", "not run"]; continue
                T, F, NW = x["target"], int(x["fit_weeks"]), len(x["target"])
                if k not in x: cells += ["-", "-"]; continue
                w = x[k].mean(0) if k in ("base", "pol") else x[k]
                cells += ["-" if k == "xgb" else f"{rmse(w, T, 0, F):.0f}", f"{rmse(w, T, F, NW):.0f}"]
            out.append(f"| {lab} | " + " | ".join(cells) + " |")
        out.append("")
    window_table("The old test: version 1's fit window",
                 "Every model fitted to the 9 weeks Sep 16 - Nov 17 and forecasting the 5 weeks from the order, Nov 18 - Dec 22 "
                 "(`FIT_END=2020-11-18`: `run_experiment_fit1118.npz`, `xgb_fit1118.npz`); everything else as in the main run.",
                 9, 5, "run_experiment_fit1118.npz", "xgb_fit1118.npz")
    out += ["## Without the infections from outside the county (version 2)", "",
            "The people we do not simulate as infectious as the county's own workers at work or students at school at "
            "the time (`OUTSIDE=0`), as in version 2; everything else as in each test.", ""]
    window_table("The main test", "`run_experiment_nooutside.npz`.", 7, 7, "run_experiment_nooutside.npz", "xgb.npz", "###")
    window_table("The old test", "`run_experiment_nooutside_fit1118.npz`.", 9, 5, "run_experiment_nooutside_fit1118.npz",
                 "xgb_fit1118.npz", "###")
    out += ["## The season (tried, not kept)", "",
            "Transmission in the agent model and SEIR following the season by a published amount (`src/season.py`, "
            "`SEASON=1`; Gavenčiak et al. 2022: 42.1% lower at the summer trough than on January 1), the same factor for "
            "both and nothing fitted; XGBoost has no season. Tried on Nov 20 as the main run after Wael's review and "
            "dropped on Nov 21 (PROJECT_HISTORY.md section 9); rerun with the infections from outside on Nov 25.", ""]
    window_table("The main test", "As the main run, with the season (`run_experiment_season.npz`).",
                 7, 7, "run_experiment_season.npz", "xgb.npz", "###")
    window_table("The old test", "As the old test, with the season (`run_experiment_season_fit1118.npz`).",
                 9, 5, "run_experiment_season_fit1118.npz", "xgb_fit1118.npz", "###")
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
