"""Every person's profile, checked against their record before any schedule is generated (run_on_gpu.sh runs it
first and stops on a failure). Each rule is a fact the prompt must state, or must not contradict.
Added 2026-11-15 after an edit left most profiles contradicting themselves; rewritten 2026-11-17 for the fuller profile.

    COUNTY=sanilac python3 src/schedules/check_profiles.py
"""
import collections, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import county, pums, profiles, places

WORKS, NOT_WORK, RETIRED = "Works as", "Does not currently work.", "Is retired."
CHILD = ("Is a young child, not yet at school.", "Is a child and does not go to school.")
SCHOOL = ("Is in ", "Is a college student", "Is a graduate student", "Goes to a private preschool or daycare.")

def rules(p, i, t, world):
    """(rule, broken?) for person i with profile text t."""
    home = p["lives"][i] == "home"; worker = bool(p["employed"][i] and p["job"][i]); student = bool(p["student"][i])
    age = int(p["age"][i]); has = lambda s: s in t; count = lambda s: t.count(s)
    if p["lives"][i] == "institution":                 # institution residents: a short fixed description
        return [("institution resident: a facility, no work", "Lives in a" not in t or WORKS in t or "spends the day inside" not in t)]
    child = any(has(c) for c in CHILD)
    wfh = p["commute"][i] == "works from home"
    return [
        ("worker: works, and nothing saying otherwise", worker and (not has(WORKS) or has(NOT_WORK) or has(RETIRED) or child)),
        ("not a worker: no work", not worker and has(WORKS)),
        ("student: a school line and nothing saying otherwise", student and (not any(has(s) for s in SCHOOL) or child)),
        ("not a student: no school line", not student and any(has(s) for s in SCHOOL)),
        ("not working, not a student: one status line for their age",
         not worker and not student and [has(NOT_WORK), has(RETIRED), child] != [16 <= age < 65, age >= 65, age < 16]),
        ("school: a pupil with a school is told its name",
         student and int(p["grade"][i]) <= 14 and world["school"][i] >= 0 and " at " not in t.split("Is in ")[-1][:200]),
        ("school: a pupil at a private school elsewhere or home school is told the census does not say which",
         student and int(p["grade"][i]) not in (1,) and int(p["grade"][i]) <= 14 and world["school"][i] == -2
         and "the census does not say which" not in t),
        ("work place: a worker who goes to work is told where", worker and not wfh and world["work_block"][i] != ""
         and not (has("Works in ") or has("Works outside the county") or has("Works on the farm.") or has("Works at or near home."))),
        ("facility: an institution resident is told its kind", p["lives"][i] == "institution" and not
         (has("Lives in a nursing home") == (world["facility"][i] == "nursing"))),
        ("no numbers that read wrong", has(" 1 miles") or has("$0 ") or has(" CDP") or has("about 0 ")),
        ("college class mode: exactly for college students", count("this autumn this person takes") != int(p["college_mode"][i] >= 0)),
        ("caution: exactly one line", count("this autumn this person has") != 1),
        ("church: exactly one line", count("Goes to church in person") + count("Does not go to church in person") != 1),
        ("church line matches the record", has("Goes to church in person") != bool(p["church"][i])),
        ("car: the no-car line exactly for households without one, and they do not drive alone",
         has("has no car") != bool(p["no_car"][i] and home) or (p["no_car"][i] and has("Drives to work alone"))),
        ("errands difficulty: exactly for those with it", has("difficulty doing errands alone") != bool(p["errands_difficulty"][i])),
        ("weekend work: the weekend line exactly for weekend workers",
         worker and has("Usually works at weekends too.") != bool(p["weekend_work"][i])),
        ("county named once", count(f"{county.COUNTY} County, Michigan") != 1),
        ("written cleanly", has("  ") or has("..") or has(" ,") or any(s[:1].islower() for s in t.split(". ") if s)),
    ]

def main():
    pop = pums.load(target=county.POP); P = places.load(); world = places.assign(pop, P)
    by = collections.defaultdict(list)
    for i, h in enumerate(pop["hid"]):
        if pop["lives"][i] == "home": by[int(h)].append(i)
    broken = collections.defaultdict(list)
    for i in range(pop["n"]):
        members = [j for j in by.get(int(pop["hid"][i]), []) if j != i] if pop["lives"][i] == "home" else []
        t = profiles.text(pop, i, members, P, world)
        for rule, bad in rules(pop, i, t, world):
            if bad: broken[rule].append((i, t))
    print(f"{county.COUNTY}: {pop['n']:,} profiles checked")
    for rule, cases in broken.items():
        print(f"  BROKEN ({len(cases)}): {rule}")
        for i, t in cases[:2]: print(f"     person {i}: {t}")
    print("  all rules hold" if not broken else "  PROFILE CHECK FAILED")
    sys.exit(1 if broken else 0)

if __name__ == "__main__":
    main()
