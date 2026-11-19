"""Quality gate on the test sample (run_on_gpu.sh), run before any full generation.

Criteria were set from measured failures of earlier configurations. Behaviour
(who works while sick) is reported but NOT gated: it is the model's judgement,
and gating on it would push us back toward instructing the answer."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]   # schedules/ and src/
import county
H, W, R, S, C, M, F, V, G, P, E, N = range(12)       # schedule letters (generate.LETTERS); R: working from home
OUT = (C, F, V, G, E)                                # shops and outings with others (church apart)
WORKDAYS, SAT, SUN, NOSCHOOL, WEEKDAY_MILD, WEEKDAY_SICK = slice(0, 5), 5, 6, 8, 9, 11     # the 15 days (generate.DAYS)
GATE = dict(zero_work=0.08, corr=0.70, same_day=0.15, school=0.70, noschool=0.05,
            weekend_lo=0.20, weekend_hi=0.45, leisure=1.8, church_yes=0.60)   # the same marks as the sets of 2026-11-12

def measures(sched, pop, ok):
    """The gate's measures for one schedule set: sched (people, 15 days, 48 blocks), pop (their records), ok (whose
    answer could be read). Also used for the full sets in the report (report/facts.py)."""
    emp = pop["employed"] & (pop["lives"] == "home") & (pop["hours"] > 0) & ok
    idx = np.flatnonzero(emp)
    week = sched[:, WORKDAYS]                                            # healthy Monday to Friday, (n, 5, 48)
    wd = np.isin(week[idx], (W, R)).sum(2).mean(1) * 0.5                 # work hours per weekday, workplace or home
    acs = pop["hours"][idx] / np.where(pop["weekend_work"][idx], 6.0, 5.0)
    out = dict(parsed=float(ok.mean()), zero=float(np.mean(wd == 0)), corr=float(np.corrcoef(wd, acs)[0, 1]),
               err=float(np.abs(wd - acs).mean()), diff=float((wd - acs).mean()))
    days = [d for i in np.flatnonzero(ok) for d in week[i]]
    out["same_all"] = Counter(d.tobytes() for d in days).most_common(1)[0][1] / len(days)   # the most common weekday, of all
    # changed on 2026-11-12: the check is on weekdays with some time away from home. A day entirely at home can only
    # be written one way, and about a quarter of real autumn 2020 weekdays were spent entirely at home (ATUS,
    # compare_atus.py), so among all weekdays the most common one is a day at home in any realistic set
    away = [d.tobytes() for d in days if not np.isin(d, (H, R)).all()]
    out["same"] = Counter(away).most_common(1)[0][1] / len(away)        # the most common weekday with time away
    stu = pop["student"] & (pop["lives"] == "home") & (pop["age"] >= 5) & (pop["age"] <= 18) & ok
    si = np.flatnonzero(stu)
    out["school"] = float((week[si] == S).any(2).mean())                # school days with any school
    out["noschool"] = float(np.mean([(sched[i, NOSCHOOL] == S).any() for i in si]))
    out["school_hours"] = float((week[si] == S).sum(2).mean() * 0.5)
    ess = pop["essential"]
    for day, k in (("mild", WEEKDAY_MILD), ("sick", WEEKDAY_SICK)):
        for lab, m in (("in_person", ess & emp), ("other", emp & ~ess)):
            out[f"{day}_{lab}"] = float(np.mean([np.isin(sched[i, k], (W, R)).any() for i in np.flatnonzero(m)]))
    allw = pop["employed"] & (pop["lives"] == "home") & ok
    out["weekend"] = float(np.mean([(int(np.isin(sched[i, SAT], (W, R)).any()) + int(np.isin(sched[i, SUN], (W, R)).any())) / 2
                                    for i in np.flatnonzero(allw)]))
    hm = (pop["lives"] == "home") & ok
    out["leisure"] = float(np.isin(week[hm], OUT).sum(2).mean() * 0.5)   # weekday hours in shops and out with others
    out["church_yes"] = float(np.mean([(sched[i, SUN] == P).any() for i in np.flatnonzero(hm & pop["church"])]))
    for k, L in (("store", C), ("doctor", M), ("restaurant", F), ("visit", V), ("gathering", G), ("recreation", E)):
        out["days_" + k] = float((sched[hm][:, :7] == L).any(2).mean())          # share of healthy days with any
    out["days_out"] = float(np.isin(sched[hm][:, :7], OUT + (P,)).any(2).mean())
    out["hours_out"] = float(np.isin(sched[hm][:, :7], OUT + (P,)).sum(2).mean() * 0.5)
    out["thanksgiving_out"] = float(np.isin(sched[hm][:, 7], (V, G, F)).any(1).mean())
    return out

def main(path, label):
    sched = np.load(path); meta = json.load(open(path + ".meta.json"))
    # the people the schedules were written for, as saved with them (generate.py); rebuilding them with today's
    # pums.py would pair old schedules with different people (fixed 2026-11-16)
    n = sched.shape[0]; pop = dict(np.load(path.replace(".npy", ".pop.npz"), allow_pickle=True))
    full = len(pop["age"])                                   # a test set is the county's first n people
    pop = {k: (v[:n] if getattr(v, "shape", ())[:1] == (full,) else v) for k, v in pop.items()}
    ok = np.ones(n, bool); ok[np.array(meta["bad"], dtype=int)] = False
    m = measures(sched, pop, ok)
    zero, corr, err, same, same_all, school, noschool, sh, we, leis, ch_y = (m[k] for k in (
        "zero", "corr", "err", "same", "same_all", "school", "noschool", "school_hours", "weekend", "leisure",
        "church_yes"))
    sick = {"in-person job": m["sick_in_person"], "other job": m["sick_other"]}
    passed = (meta.get("first_unparsed", 0) <= 0.05 * n and m["parsed"] > 0.95 and zero < GATE["zero_work"] and corr > GATE["corr"] and
              same < GATE["same_day"] and school > GATE["school"] and noschool < GATE["noschool"] and
              GATE["weekend_lo"] < we < GATE["weekend_hi"] and leis < GATE["leisure"] and ch_y > GATE["church_yes"])
    lines = ["=" * 62, f"GATE  {label}   ({n} people, {100*m['parsed']:.1f}% parsed; "
             f"{meta.get('first_unparsed', 0)} needed asking again, {meta.get('n_bad', 0)} still unreadable)",
             f"  employed with no weekday work  {zero:6.1%}   need < {GATE['zero_work']:.0%}",
             f"  correlation with ACS hours     {corr:6.2f}   need > {GATE['corr']:.2f}",
             f"  error per person               {err:6.2f} h/day",
             f"  share with the same day        {same:6.1%}   need < {GATE['same_day']:.0%}  (weekdays with time away)",
             f"  most common weekday, all days  {same_all:6.1%}   (reported only; usually a day at home)",
             f"  students at school, school day {school:6.1%}   need > {GATE['school']:.0%}  ({sh:.1f} h)",
             f"  students at school, no-school  {noschool:6.1%}   need < {GATE['noschool']:.0%}",
             f"  workers working a weekend day  {we:6.1%}   need {GATE['weekend_lo']:.0%}-{GATE['weekend_hi']:.0%}  (BLS 31%)",
             f"  weekday shops + outings        {leis:6.2f} h  need < {GATE['leisure']} h  (ATUS autumn 2020: 1.2 h)",
             f"  churchgoers at church Sunday   {ch_y:6.1%}   need > {GATE['church_yes']:.0%}",
             "  healthy days with (reported only): " + "  ".join(f"{k} {m['days_' + k]:.0%}" for k in ("store", "doctor", "restaurant", "visit", "gathering", "recreation")),
             f"  healthy days with any outing   {m['days_out']:6.1%}   {m['hours_out']:.2f} h a day   Thanksgiving with others {m['thanksgiving_out']:.0%}",
             f"  work while sick (reported only) in-person {sick['in-person job']:.0%}  other {sick['other job']:.0%}",
             f"  VERDICT: {'PASS' if passed else 'FAIL'}", "=" * 62]
    print("\n".join(lines))
    open(county.SCHEDULES / "gate" / "GATE_REPORT.txt", "a").write("\n".join(lines) + "\n")
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
