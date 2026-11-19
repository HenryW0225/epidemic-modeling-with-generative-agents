"""How realistic are the schedules? Compared with the American Time Use Survey (ATUS) diaries of fall 2020.

Each ATUS respondent (age 15+, not in an institution) reports one day, with where every activity happened. Used here:
the diaries of September 1 - November 17, 2020 (the autumn before the November 18 order, the weeks the fall schedules
describe), not holidays, of people in non-metropolitan areas like Sanilac and Huron (GTMETSTA 2), weighted with the
2020 survey weights (TU20FWGT). Against them: the schedules' healthy days for
the county's residents aged 15+ living at home, their own Monday to Friday and Saturday and Sunday, each day one
sample like a diary. Places, by the diary's location codes (TEWHERE):
    home              1 home or yard; -1 no location asked (sleeping, grooming, personal care)
    work              2 workplace
    school            8 school
    shops, errands    6 grocery store, 7 other store or mall, 30 bank, 32 post office; buying food to take away at a
                      restaurant (activity 070103 at 4)
    with others       3 someone else's home, 4 restaurant or bar (eating, drinking, the rest), 5 place of worship,
                      31 gym or health club
    other             9 outdoors away from home, 10 library, 11 other place, 89 unspecified, -2/-3 unknown
    travel            12-21, 99 (the schedules have none: commuting is added in the simulation)
Reported, by group: average hours a day in each place; the share of people who go with others or to shops at all;
the spread (50th, 75th and 90th percentile) of time with others and in shops; and when in the day people are away.
The survey files (data/atus2020/*.zip) are the BLS 2020 ATUS microdata, as downloaded.

    COUNTY=sanilac python3 src/schedules/compare_atus.py counties/sanilac/schedules/sched_base.npy
"""
import csv, io, sys, zipfile
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent.parent)]
import county

PLACES = ["home", "work", "school", "shops, errands", "with others", "other", "travel"]
CODES = {"home": [1, -1], "work": [2], "school": [8], "shops, errands": [6, 7, 30, 32], "with others": [3, 4, 5, 31],
         "other": [9, 10, 11, 89, -2, -3], "travel": list(range(12, 22)) + [99]}
# schedule letters (generate.LETTERS: H W R S C M F V G P E N) -> places; a doctor's visit (M) is "other", as in the
# diaries (TEWHERE 11)
LETTER = {0: "home", 1: "work", 2: "home", 3: "school", 4: "shops, errands", 5: "other", 6: "with others",
          7: "with others", 8: "with others", 9: "with others", 10: "with others", 11: "home"}
WORKDAYS = slice(0, 5)                                   # a schedule's healthy Monday to Friday (generate.DAYS)
FOLDER = county.SHARED / "atus2020"
# changed on 2026-11-12 from September 1 - December 31: that window includes the weeks after the November 18 order, and
# the facts about autumn days in the prompt must come from before the weeks we predict; changed on 2026-11-18 to end
# on November 3, when the forecast now starts
WINDOW = ("20200901", "20201103")

def table(name):
    """One ATUS .dat file (comma separated, with a header) straight from its zip."""
    z = zipfile.ZipFile(FOLDER / f"{name}-2020.zip")
    member = next(m for m in z.namelist() if m.lower().endswith(".dat"))
    return csv.DictReader(io.TextIOWrapper(z.open(member), encoding="latin-1"))

def atus(metro=("2",)):
    """The diaries used: per respondent, weight, weekend or not, group, and the place of every minute of the day
    (index 0 = midnight; the diary runs from 4 a.m. to 4 a.m.)."""
    date = {r["TUCASEID"]: r["TUDIARYDATE"] for r in table("atusresp")}
    people = {}
    for s in table("atussum"):
        if not (WINDOW[0] <= date[s["TUCASEID"]] <= WINDOW[1]) or s["TRHOLIDAY"] == "1" or s["GTMETSTA"] not in metro: continue
        people[s["TUCASEID"]] = dict(weight=float(s["TU20FWGT"]), weekend=s["TUDIARYDAY"] in ("1", "7"), age=int(s["TEAGE"]),
                                     working=s["TELFS"] in ("1", "2"), student=s["TESCHENR"] == "1",
                                     minute=np.full(1440, PLACES.index("other"), np.int8))
    code = {c: PLACES.index(p) for p, cs in CODES.items() for c in cs}
    for a in table("atusact"):
        p = people.get(a["TUCASEID"])
        if p is None: continue
        h, m, _ = (int(x) for x in a["TUSTARTTIM"].split(":"))
        start, dur = h * 60 + m, int(a["TUACTDUR24"])
        where = int(a["TEWHERE"])
        place = PLACES.index("shops, errands") if where == 4 and a["TRCODE"] == "070103" else code.get(where, PLACES.index("other"))
        p["minute"][np.arange(start, start + dur) % 1440] = place
    return list(people.values())

def schedules(path):
    """The schedules' healthy days, Monday to Sunday, for residents aged 15+ living at home, with their groups. Each
    day is one sampled day, as each diary is."""
    s = np.load(path, mmap_mode="r"); pop = np.load(Path(str(path).replace(".npy", ".pop.npz")), allow_pickle=True)
    m = (pop["lives"] == "home") & (pop["age"] >= 15)
    code = np.array([PLACES.index(LETTER[b]) for b in range(12)], np.int8)
    out = []
    for i in np.flatnonzero(m):
        g = dict(age=int(pop["age"][i]), working=bool(pop["employed"][i]), student=bool(pop["student"][i]), weight=1.0)
        for day in range(7):
            out.append(dict(g, weekend=day >= 5, minute=np.repeat(code[np.asarray(s[i, day])], 30)))
    return out

GROUPS = {"everyone 15+": lambda p: True,
          "working, 15-64": lambda p: p["working"] and p["age"] < 65,
          "not working, 18-64, not a student": lambda p: not p["working"] and 18 <= p["age"] < 65 and not p["student"],
          "65 and over": lambda p: p["age"] >= 65}

def wq(x, w, q):
    """Weighted quantile."""
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]; c = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(c, q)])

def describe(days):
    w = np.array([d["weight"] for d in days]); M = np.vstack([d["minute"] for d in days])
    hrs = {p: (M == k).sum(1) / 60 for k, p in enumerate(PLACES)}
    out = {p: float(np.average(h, weights=w)) for p, h in hrs.items()}
    for p in ("with others", "shops, errands"):
        out[f"{p}: any"] = float(np.average(hrs[p] > 0, weights=w))
        out[f"{p}: p50/p75/p90"] = "/".join(f"{wq(hrs[p], w, q):.1f}" for q in (0.5, 0.75, 0.9))
    away = (M != PLACES.index("home"))
    out["away from home, by hour"] = " ".join(f"{np.average(away[:, 60 * h:60 * h + 60].mean(1), weights=w):.2f}" for h in range(6, 24, 2))
    out["n"] = len(days)
    return out

def sunday_worship():
    """Share of diary Sundays with any time at a place of worship (TEWHERE 5), same diaries as atus()."""
    date = {r["TUCASEID"]: r["TUDIARYDATE"] for r in table("atusresp")}
    sun = {s["TUCASEID"]: float(s["TU20FWGT"]) for s in table("atussum") if WINDOW[0] <= date[s["TUCASEID"]] <= WINDOW[1]
           and s["TRHOLIDAY"] != "1" and s["GTMETSTA"] == "2" and s["TUDIARYDAY"] == "1"}
    went = {k: False for k in sun}
    for a in table("atusact"):
        if a["TUCASEID"] in sun and a["TEWHERE"] == "5": went[a["TUCASEID"]] = True
    return sum(sun[k] for k in sun if went[k]) / sum(sun.values())

def facts():
    """The numbers in the prompt's paragraph of diary facts (data/diary_facts_fall2020.txt), same diaries as atus():
    days with time with other people away from home (someone else's home, eating or drinking at a restaurant or bar,
    a place of worship, a gym), with picking up takeout counted as an errand as the schedules' places count it."""
    date = {r["TUCASEID"]: r["TUDIARYDATE"] for r in table("atusresp")}
    ppl = {s["TUCASEID"]: dict(w=float(s["TU20FWGT"]), weekend=s["TUDIARYDAY"] in ("1", "7"), work=0, work_home=0,
                               other_home=0, eat_out=0, pickup=0, worship=0, gym=0, errand=0, away=0,
                               others_min=np.zeros(1440, bool), errand_min=np.zeros(1440, bool))
           for s in table("atussum") if WINDOW[0] <= date[s["TUCASEID"]] <= WINDOW[1] and s["TRHOLIDAY"] != "1"
           and s["GTMETSTA"] == "2"}
    for a in table("atusact"):
        p = ppl.get(a["TUCASEID"])
        if p is None: continue
        where, act, dur = int(a["TEWHERE"]), a["TRCODE"], int(a["TUACTDUR24"])
        h, m, _ = (int(x) for x in a["TUSTARTTIM"].split(":")); mins = np.arange(h * 60 + m, h * 60 + m + dur) % 1440
        if act.startswith("05"): p["work"] += dur; p["work_home"] += dur * (where == 1)
        if where not in (1, -1): p["away"] += dur
        if where == 3: p["other_home"] += dur; p["others_min"][mins] = True
        elif where == 4 and act == "070103": p["pickup"] += dur; p["errand_min"][mins] = True   # buying food to take away
        elif where == 4: p["eat_out"] += dur; p["others_min"][mins] = True
        elif where == 5: p["worship"] += dur; p["others_min"][mins] = True
        elif where == 31: p["gym"] += dur; p["others_min"][mins] = True
        elif where in (6, 7, 30, 32): p["errand"] += dur; p["errand_min"][mins] = True
    P = list(ppl.values()); w = np.array([p["w"] for p in P]); wkd = np.array([not p["weekend"] for p in P])
    avg = lambda x, m=None: float(np.average(np.asarray(x, float)[m], weights=w[m])) if m is not None else float(np.average(np.asarray(x, float), weights=w))
    others = np.array([p["others_min"].sum() for p in P]); errands = np.array([p["errand_min"].sum() for p in P])
    any_o = others > 0; any_e = errands > 0
    by_hour = np.array([p["others_min"] for p in P])[any_o]
    out = dict(n=len(P), n_weekday=int(wkd.sum()),
               days_with_others=avg(any_o), weekday_with_others=avg(any_o, wkd), weekend_with_others=avg(any_o, ~wkd),
               weekday_other_home=avg([p["other_home"] > 0 for p in P], wkd),
               weekday_eat_out=avg([p["eat_out"] > 0 for p in P], wkd),
               weekday_pickup_only=avg([p["pickup"] > 0 and p["eat_out"] == 0 for p in P], wkd),
               others_under_1h=float(np.average(others[any_o] < 60, weights=w[any_o])),
               others_1_3h=float(np.average((others[any_o] >= 60) & (others[any_o] <= 180), weights=w[any_o])),
               others_over_3h=float(np.average(others[any_o] > 180, weights=w[any_o])),
               others_by_period={f"{a:02d}-{b:02d}": float(np.average(by_hour[:, a * 60:b * 60].sum(1) / np.maximum(by_hour.sum(1), 1), weights=w[any_o]))
                                 for a, b in ((4, 11), (11, 15), (15, 19), (19, 24))},
               days_errands=avg(any_e), errands_1h_or_less=float(np.average(errands[any_e] <= 60, weights=w[any_e])),
               days_all_home=avg([p["away"] == 0 for p in P]))
    wk = np.array([p["work"] >= 60 for p in P]) & wkd                 # a working day: an hour of work or more
    out["working_days_all_home"] = float(np.average([p["work_home"] == p["work"] for p in np.array(P)[wk]], weights=w[wk]))
    out["n_working_days"] = int(wk.sum())
    return out

def work_at_home(path):
    """Workers 15-64 on weekdays: the share of their work time spent working at home, in the diaries (work activities,
    codes 05xxxx, at home) and in the schedules (R against W and R)."""
    date = {r["TUCASEID"]: r["TUDIARYDATE"] for r in table("atusresp")}
    ppl = {s["TUCASEID"]: float(s["TU20FWGT"]) for s in table("atussum") if WINDOW[0] <= date[s["TUCASEID"]] <= WINDOW[1]
           and s["TRHOLIDAY"] != "1" and s["GTMETSTA"] == "2" and s["TELFS"] in ("1", "2") and int(s["TEAGE"]) < 65
           and s["TUDIARYDAY"] not in ("1", "7")}
    home, all_ = {k: 0.0 for k in ppl}, {k: 0.0 for k in ppl}
    for a in table("atusact"):
        if a["TUCASEID"] in ppl and a["TRCODE"].startswith("05"):
            all_[a["TUCASEID"]] += int(a["TUACTDUR24"]); home[a["TUCASEID"]] += int(a["TUACTDUR24"]) * (a["TEWHERE"] == "1")
    w = np.array([ppl[k] for k in ppl]); h = np.array([home[k] for k in ppl]); a = np.array([all_[k] for k in ppl])
    atus_share = float((w * h).sum() / (w * a).sum())
    # its 95% range from resampling the diaries (few working weekday diaries in this window)
    r = np.random.default_rng(0); i = r.integers(0, len(w), (2000, len(w)))
    work_at_home.range = np.percentile((w[i] * h[i]).sum(1) / (w[i] * a[i]).sum(1), [2.5, 97.5]); work_at_home.n = len(w)
    s = np.load(path, mmap_mode="r"); pop = np.load(Path(str(path).replace(".npy", ".pop.npz")), allow_pickle=True)
    m = (pop["lives"] == "home") & pop["employed"] & (pop["age"] >= 15) & (pop["age"] < 65)
    wd = np.asarray(s[m][:, WORKDAYS])
    return atus_share, float((wd == 2).sum() / max(np.isin(wd, (1, 2)).sum(), 1))       # R against W and R

# pass marks, fixed on 2026-11-11 before any schedule written with the new prompt was seen (everyone 15+, weekdays
# and weekends): the share with any time with others or in shops within 10 points of the diaries, and the hours
# within 40%; on weekends the top tenth of people spend at least 3 hours with others; work from home 8-35% of
# weekday work time (diaries 13%); when people are away from home, by 2-hour period, correlated at least 0.9; and
# no one weekday schedule shared by more than 15% of people
def verdict(A, B, wah, path):
    out = []
    for weekend in (False, True):
        a = describe([d for d in A if d["weekend"] == weekend]); b = describe([d for d in B if d["weekend"] == weekend])
        day = "weekend" if weekend else "weekday"
        for p in ("with others", "shops, errands"):
            out.append((f"{day}: share with any {p}", abs(b[f"{p}: any"] - a[f"{p}: any"]) <= 0.10,
                        f"{b[f'{p}: any']:.0%} vs {a[f'{p}: any']:.0%}"))
            out.append((f"{day}: hours {p}", abs(b[p] / a[p] - 1) <= 0.40, f"{b[p]:.2f} vs {a[p]:.2f}"))
        ra = np.array(a["away from home, by hour"].split(), float); rb = np.array(b["away from home, by hour"].split(), float)
        out.append((f"{day}: when people are away (correlation)", np.corrcoef(ra, rb)[0, 1] >= 0.9, f"{np.corrcoef(ra, rb)[0, 1]:.2f}"))
        if weekend:
            p90 = float(b["with others: p50/p75/p90"].split("/")[2])
            out.append(("weekend: top tenth with others 3 h or more", p90 >= 3, f"{p90:.1f} h"))
    out.append(("work from home, share of weekday work time", 0.08 <= wah[1] <= 0.35, f"{wah[1]:.0%} vs {wah[0]:.0%}"))
    s = np.load(path, mmap_mode="r"); pop = np.load(Path(str(path).replace(".npy", ".pop.npz")), allow_pickle=True)
    wd = np.asarray(s[pop["lives"] == "home"][:, WORKDAYS]).reshape(-1, 48)
    common = max(np.unique(wd, axis=0, return_counts=True)[1]) / len(wd)          # among all weekdays
    out.append(("most common weekday schedule", common <= 0.15, f"{common:.1%} of people"))
    return out

def summary(path, A=None):
    """What main() prints first, as numbers (report/facts.py quotes them): the pass marks, and each comparison of the
    schedules (first) with the diaries (second). A: the diaries, atus(), if already read."""
    A = atus() if A is None else A
    B = schedules(path)
    wah = work_at_home(path)
    out = dict(marks=verdict(A, B, wah, path),
               work_at_home=dict(schedules=wah[1], diaries=wah[0], lo=float(work_at_home.range[0]),
                                 hi=float(work_at_home.range[1]), n=work_at_home.n))
    # added on 2026-11-11 after the first week-structure test, reported beside the pass marks (not one of them): the
    # most common weekday turned out to be a day entirely at home, which is common in the diaries too
    home, O = PLACES.index("home"), PLACES.index("with others")
    for weekend in (False, True):
        da = [d for d in A if d["weekend"] == weekend]; db = [d for d in B if d["weekend"] == weekend]
        wa = np.array([d["weight"] for d in da]); a, b = describe(da), describe(db)
        ra = np.array(a["away from home, by hour"].split(), float); rb = np.array(b["away from home, by hour"].split(), float)
        # a half-hour schedule cannot show a visit shorter than about 15 minutes, which the diaries record
        out["weekend" if weekend else "weekday"] = dict(
            at_home=(float(np.mean([(d["minute"] == home).all() for d in db])),
                     float(np.average([(d["minute"] == home).all() for d in da], weights=wa))),
            with_others_15=(float(np.mean([(d["minute"] == O).sum() >= 15 for d in db])),
                            float(np.average([(d["minute"] == O).sum() >= 15 for d in da], weights=wa))),
            with_others_any=(b["with others: any"], a["with others: any"]), with_others_hours=(b["with others"], a["with others"]),
            shop_any=(b["shops, errands: any"], a["shops, errands: any"]), shop_hours=(b["shops, errands"], a["shops, errands"]),
            away_corr=float(np.corrcoef(ra, rb)[0, 1]))
    # Sundays at church: the schedules' Sundays with any church (P) against diary Sundays at a place of worship
    s = np.load(path, mmap_mode="r"); pop = np.load(Path(str(path).replace(".npy", ".pop.npz")), allow_pickle=True)
    m = (pop["lives"] == "home") & (pop["age"] >= 15)
    out["church"] = (float((np.asarray(s[m, 6]) == 9).any(1).mean()), sunday_worship())
    wd = np.asarray(s[pop["lives"] == "home"][:, WORKDAYS]).reshape(-1, 48); wd = wd[(wd != 0).any(1)]
    out["common_away_weekday"] = max(np.unique(wd, axis=0, return_counts=True)[1]) / len(wd)
    return out, A, B

def main(path):
    S, A, B = summary(path)
    w = S["work_at_home"]
    print(f"working 15-64, weekday: share of work time at home   ATUS {w['diaries']:.0%} (95% range {w['lo']:.0%}-{w['hi']:.0%}, "
          f"{w['n']} diaries)   schedules {w['schedules']:.0%}\n")
    marks = S["marks"]
    print("PASS MARKS: " + ("ALL PASSED" if all(ok for _, ok, _ in marks) else "NOT ALL PASSED"))
    for name, ok, val in marks: print(f"   {'pass' if ok else 'FAIL'}  {name:46s} {val}")
    for k in ("weekday", "weekend"):
        print(f"   also  {k + ': days entirely at home':46s} {S[k]['at_home'][0]:.0%} vs {S[k]['at_home'][1]:.0%}")
    print(f"   also  {'Sundays at church':46s} {S['church'][0]:.0%} vs {S['church'][1]:.0%}")
    for k in ("weekday", "weekend"):
        print(f"   also  {k + ': share with others 15 min or more':46s} "
              f"{S[k]['with_others_15'][0]:.0%} vs {S[k]['with_others_15'][1]:.0%}")
    print(f"   also  {'most common weekday among days with time away':46s} {S['common_away_weekday']:.1%}")
    print()
    print(f"{county.COUNTY}: schedules {Path(path).name} against ATUS diaries, {WINDOW[0]}-{WINDOW[1]}, non-metropolitan, not holidays\n")
    for gname, f in GROUPS.items():
        for weekend in (False, True):
            a = describe([d for d in A if f(d) and d["weekend"] == weekend]); b = describe([d for d in B if f(d) and d["weekend"] == weekend])
            print(f"{gname}, {'weekend' if weekend else 'weekday'}   (ATUS diaries {a['n']}, schedule days {b['n']})")
            for k in a:
                if k == "n": continue
                fa, fb = (f"{a[k]:.2f}", f"{b[k]:.2f}") if isinstance(a[k], float) else (a[k], b[k])
                print(f"   {k:34s} ATUS {fa:>28s}   schedules {fb:>28s}")
            print()

if __name__ == "__main__":
    main(sys.argv[1])
