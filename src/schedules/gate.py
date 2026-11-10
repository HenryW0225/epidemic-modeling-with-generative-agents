"""Quality gate on a 400-person sample, run before any full generation.

Criteria were set from measured failures of earlier configurations. Behaviour
(who works while sick) is reported but NOT gated: it is the model's judgement,
and gating on it would push us back toward instructing the answer."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]   # schedules/ and src/
import county, pums
W, S = 1, 2
WEEKDAY, NOSCHOOL = 0, 1
GATE = dict(zero_work=0.08, corr=0.70, same_day=0.15, school=0.70, noschool=0.05,
            weekend_lo=0.20, weekend_hi=0.45, leisure=1.8, church_yes=0.60, church_no=0.30)

def main(path, label):
    sched = np.load(path); meta = json.load(open(path + ".meta.json"))
    n = sched.shape[0]; pop = pums.load(target=n)
    ok = np.ones(n, bool); ok[np.array(meta["bad"], dtype=int)] = False
    emp = pop["employed"] & (pop["lives"] == "home") & (pop["hours"] > 0) & ok
    idx = np.flatnonzero(emp)
    wd = (sched[idx, WEEKDAY, 0, :] == W).sum(1) * 0.5
    acs = pop["hours"][idx] / np.where(pop["weekend_work"][idx], 6.0, 5.0)
    zero = float(np.mean(wd == 0)); corr = float(np.corrcoef(wd, acs)[0, 1])
    err = float(np.abs(wd - acs).mean())
    days = [sched[i, WEEKDAY, 0, :].tobytes() for i in np.flatnonzero(ok)]
    same = Counter(days).most_common(1)[0][1] / len(days)
    stu = pop["student"] & (pop["lives"] == "home") & (pop["age"] >= 5) & (pop["age"] <= 18) & ok
    si = np.flatnonzero(stu)
    school = float(np.mean([(sched[i, WEEKDAY, 0] == S).any() for i in si]))
    noschool = float(np.mean([(sched[i, NOSCHOOL, 0] == S).any() for i in si]))
    sh = float((sched[si, WEEKDAY, 0, :] == S).sum(1).mean() * 0.5)
    ess = pop["essential"]
    sick = {lab: float(np.mean([(sched[i, WEEKDAY, 2] == W).any() for i in np.flatnonzero(m)]))
            for lab, m in (("in-person job", ess & emp), ("other job", emp & ~ess))}
    SAT, SUN, C, O = 2, 3, 3, 5
    allw = pop["employed"] & (pop["lives"] == "home") & ok
    we = float(np.mean([(int((sched[i, SAT, 0] == W).any()) + int((sched[i, SUN, 0] == W).any())) / 2
                        for i in np.flatnonzero(allw)]))
    hm = (pop["lives"] == "home") & ok
    leis = float(np.mean([((sched[i, WEEKDAY, 0] == C) | (sched[i, WEEKDAY, 0] == O)).sum() * 0.5
                          for i in np.flatnonzero(hm)]))
    sunO = lambda m: float(np.mean([(sched[i, SUN, 0, 16:26] == O).any() for i in np.flatnonzero(m)]))
    ch_y, ch_n = sunO(hm & pop["church"]), sunO(hm & ~pop["church"])
    passed = (ok.mean() > 0.95 and zero < GATE["zero_work"] and corr > GATE["corr"] and
              same < GATE["same_day"] and school > GATE["school"] and noschool < GATE["noschool"] and
              GATE["weekend_lo"] < we < GATE["weekend_hi"] and leis < GATE["leisure"] and
              ch_y > GATE["church_yes"] and ch_n < GATE["church_no"])
    lines = ["=" * 62, f"GATE  {label}   ({n} people, {100*ok.mean():.1f}% parsed)",
             f"  employed with no weekday work  {zero:6.1%}   need < {GATE['zero_work']:.0%}",
             f"  correlation with ACS hours     {corr:6.2f}   need > {GATE['corr']:.2f}",
             f"  error per person               {err:6.2f} h/day",
             f"  share with the same day        {same:6.1%}   need < {GATE['same_day']:.0%}",
             f"  students at school, school day {school:6.1%}   need > {GATE['school']:.0%}  ({sh:.1f} h)",
             f"  students at school, no-school  {noschool:6.1%}   need < {GATE['noschool']:.0%}",
             f"  workers working a weekend day  {we:6.1%}   need {GATE['weekend_lo']:.0%}-{GATE['weekend_hi']:.0%}  (BLS 31%)",
             f"  weekday shops + outings        {leis:6.2f} h  need < {GATE['leisure']} h  (ATUS ~1.2 h)",
             f"  out Sun 08-13, churchgoers     {ch_y:6.1%}   need > {GATE['church_yes']:.0%}",
             f"  out Sun 08-13, everyone else   {ch_n:6.1%}   need < {GATE['church_no']:.0%}",
             f"  work while sick (reported only) in-person {sick['in-person job']:.0%}  other {sick['other job']:.0%}",
             f"  VERDICT: {'PASS' if passed else 'FAIL'}", "=" * 62]
    print("\n".join(lines))
    open(county.SCHEDULES / "gate" / "GATE_REPORT.txt", "a").write("\n".join(lines) + "\n")
    sys.exit(0 if passed else 1)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
