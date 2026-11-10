"""Close look at the 400-person gate schedules: realism and spread, and how the same people
change under the Nov 18 order.

    COUNTY=sanilac python3 src/schedules/inspect_gate.py counties/sanilac/schedules/gate/gate_base.npy counties/sanilac/schedules/gate/gate_pol.npy
"""
import json, sys
from collections import Counter
import numpy as np

H, W, S, C, T, O, N = range(7)
NAMES = ["home", "work", "school", "shop", "commute", "out with others", "care home"]
DAYS = ["weekday", "weekday, no school", "Saturday", "Sunday"]
STATES = ["fine", "mild", "sick", "recovering"]

def hours(s, letter):
    return (s == letter).sum(-1) * 0.5

def show(row):
    out, a = [], 0
    for b in range(1, 49):
        if b == 48 or row[b] != row[a]:
            out.append(f"{a//2:02d}:{30*(a%2):02d}-{b//2:02d}:{30*(b%2):02d} {NAMES[row[a]]}"); a = b
    return " | ".join(out)

def roles(pop):
    emp, stu, age = pop["employed"], pop["student"], pop["age"]
    inst = pop["lives"] == "institution"
    return {"workers": emp & ~inst, "students": stu & ~emp & ~inst, "65+ not working": ~emp & ~stu & (age >= 65) & ~inst,
            "under 65 not working": ~emp & ~stu & (age < 65) & (age >= 5) & ~inst, "care-home residents": inst}

def main(base_path, pol_path):
    b = np.load(base_path); p = np.load(pol_path)
    pop = dict(np.load(base_path.replace(".npy", ".pop.npz"), allow_pickle=True))
    pop2 = dict(np.load(pol_path.replace(".npy", ".pop.npz"), allow_pickle=True))
    assert all(np.array_equal(pop[k], pop2[k]) for k in pop), "the two gate runs used different people"
    bad = set(json.load(open(base_path + ".meta.json"))["bad"]) | set(json.load(open(pol_path + ".meta.json"))["bad"])
    ok = np.array([i not in bad for i in range(len(b))]); n = int(ok.sum())
    print(f"{len(b)} people, {n} parsed in both runs\n")
    R = {k: v & ok for k, v in roles(pop).items()}

    print("1. HOURS PER DAY, healthy, fall 2020 schedules (mean; in brackets the 10th-90th percentile)")
    for d in range(4):
        print(f"  {DAYS[d]}")
        for name, m in R.items():
            if m.sum() == 0: continue
            parts = []
            for L in (W, S, C, O, N):
                h = hours(b[m, d, 0], L)
                if h.mean() >= 0.05: parts.append(f"{NAMES[L]} {h.mean():.1f} [{np.percentile(h, 10):.1f}-{np.percentile(h, 90):.1f}]")
            print(f"    {name:22s} n={int(m.sum()):>3}  " + ", ".join(parts))

    print("\n2. HOURS OUT OF HOME BY HEALTH STATE (weekday, everyone not in a care home)")
    m = ok & (pop["lives"] != "institution")
    print("   " + "  ".join(f"{STATES[h]} {(b[m, 0, h] != H).sum(1).mean() * 0.5:.1f} h" for h in range(4)))

    print("\n3. SPREAD")
    wd = [b[i, 0, 0].tobytes() for i in np.flatnonzero(ok)]
    print(f"   distinct healthy weekdays: {len(set(wd))} of {n}; most common shared by {Counter(wd).most_common(1)[0][1]}")
    w = R["workers"] & (pop["arrive"] >= 0)
    def start_of(row):          # a shift that runs past midnight starts at its last W stretch
        r = row == W
        if not r.any(): return -1
        if r[0] and r[-1] and not r.all(): return (48 - np.argmax(~r[::-1])) * 30
        return np.argmax(r) * 30
    start = np.array([start_of(b[i, 0, 0]) for i in np.flatnonzero(w)])
    acs = pop["arrive"][w]; has = start >= 0
    print(f"   work start vs ACS arrival time: correlation {np.corrcoef(start[has], acs[has])[0, 1]:.2f}, "
          f"mean difference {np.abs(start[has] - acs[has]).mean():.0f} min")
    print("   work start times (healthy weekday):", dict(sorted(Counter((start[has] // 60).tolist()).items())))

    print("\n4. CHANGE UNDER THE NOV 18 ORDER (same people, healthy; hours per day)")
    for d in range(4):
        parts = []
        for L in (W, S, C, O):
            for name, m in R.items():
                if L == W and name != "workers": continue
                if L == S and name != "students": continue
                if L in (C, O) and name not in ("workers", "65+ not working", "under 65 not working", "students"): continue
                x, y = hours(b[m, d, 0], L).mean(), hours(p[m, d, 0], L).mean()
                if x >= 0.05 or y >= 0.05:
                    parts.append(f"{NAMES[L]} ({name}) {x:.2f}->{y:.2f}")
        print(f"   {DAYS[d]:18s} " + "; ".join(parts))
    changed = np.array([(b[i] != p[i]).any() for i in np.flatnonzero(ok)]).mean()
    print(f"   people whose schedules changed at all: {changed:.0%}")

    print("\n5. EXAMPLES (random people): healthy weekday and Saturday, fall vs Nov 18")
    rng = np.random.default_rng(5)
    for i in rng.choice(np.flatnonzero(ok & (pop["lives"] == "home")), 6, replace=False):
        who = f"age {int(pop['age'][i])}, " + (str(pop["job"][i]) if pop["employed"][i] else
              ("student grade code " + str(int(pop["grade"][i])) if pop["student"][i] else "not working"))
        print(f"   person {i} ({who}{', churchgoer' if pop['church'][i] else ''})")
        for d in (0, 2, 3):
            print(f"      {DAYS[d]:9s} fall   {show(b[i, d, 0])}")
            if (b[i, d, 0] != p[i, d, 0]).any(): print(f"      {'':9s} Nov 18 {show(p[i, d, 0])}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
