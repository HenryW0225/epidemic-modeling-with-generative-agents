"""Every person's profile, checked against their record before any schedule is generated (run_on_gpu.sh runs it
first and stops on a failure). Each rule is a fact the prompt must state, or must not contradict.
Added 2026-11-15 after an edit left most profiles contradicting themselves (workers also "do not currently work").

    COUNTY=sanilac python3 src/schedules/check_profiles.py [n people; default the whole county]
"""
import collections, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]
import county, pums, profiles

WORKS, NOT_WORK, RETIRED, CHILD = "Works as", "Does not currently work", "Is retired and does not work", \
    "Is a child and does not attend school or preschool"
SCHOOL = ("Is a student", "Is a college student", "Is a graduate student")

def rules(p, i, t):
    """(rule, broken?) for person i with profile text t."""
    home = p["lives"][i] == "home"; worker = bool(p["employed"][i] and p["job"][i]); student = bool(p["student"][i])
    age = int(p["age"][i]); has = lambda s: s in t; count = lambda s: t.count(s)
    if p["lives"][i] == "institution":                 # institution residents: a short fixed description
        return [("institution resident: a facility, no work", "lives in" not in t or WORKS in t or "Spends the day inside" not in t)]
    status = [has(WORKS), has(NOT_WORK), has(RETIRED), has(CHILD)]
    return [
        ("worker: works, and nothing saying otherwise", worker and (not has(WORKS) or has(NOT_WORK) or has(RETIRED) or has(CHILD))),
        ("not a worker: no work", not worker and (has(WORKS) or has("THIS PERSON WORKS"))),
        ("student: a school line and nothing saying otherwise", student and (not any(has(s) for s in SCHOOL) or has(CHILD))),
        ("not a student: no school line", not student and any(has(s) for s in SCHOOL)),
        ("not working, not a student: one status line for their age",
         not worker and not student and status[1:] != [16 <= age < 65, age >= 65, age < 16]),
        ("college class mode: exactly for college students", count("This autumn this person takes") != int(p["college_mode"][i] >= 0)),
        ("caution: exactly one line", count("this autumn this person has") != 1),
        ("church: exactly one line", count("ttends church in person") + count("ot attend church in person") != 1),
        ("car: the no-car line exactly for households without one, and they do not drive to work",
         has("no car of its own") != bool(p["no_car"][i]) or (p["no_car"][i] and has("Drives a car")) or (not home and has("no car"))),
        ("errands difficulty: exactly for those with it", has("difficulty doing errands alone") != bool(p["errands_difficulty"][i])),
        ("weekend work: the 6-day line exactly for weekend workers",
         worker and has("6 days a week") != bool(p["weekend_work"][i])),
        ("county named once, at the start", count(f"{county.COUNTY} County, Michigan") != 1),
        ("written cleanly", has("they takes") or has("  ") or has("..") or any(s[:1].islower() for s in t.split(". ") if s)),
    ]

def main(n=None):
    pop = pums.load(target=n) if n else pums.load()
    by = collections.defaultdict(list)
    for i, h in enumerate(pop["hid"]): by[int(h)].append(i)
    broken = collections.defaultdict(list)
    for i in range(pop["n"]):
        t = profiles.text(pop, i, [int(pop["age"][i])] + [int(pop["age"][j]) for j in by[int(pop["hid"][i])] if j != i])
        for rule, bad in rules(pop, i, t):
            if bad: broken[rule].append((i, t))
    print(f"{county.COUNTY}: {pop['n']:,} profiles checked")
    for rule, cases in broken.items():
        print(f"  BROKEN ({len(cases)}): {rule}")
        for i, t in cases[:2]: print(f"     person {i}: {t}")
    print("  all rules hold" if not broken else "  PROFILE CHECK FAILED")
    sys.exit(1 if broken else 0)

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
