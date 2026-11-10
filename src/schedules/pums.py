"""The county's population from real ACS 2015-19 PUMS microdata.

Each simulated person is an actual anonymised Census record: age, sex, occupation,
employment status, hours, commute mode and time, income, school enrolment. We sample
whole HOUSEHOLDS so that who-lives-with-whom stays realistic, which matters because
household transmission is the largest single setting.
"""
import csv, collections
import numpy as np
from county import POP, SHARED as DATA      # 2020 Census population; the PUMS files are Michigan-wide inputs
PUMAS = {"01600"}        # Michigan PUMA 26-01600: Tuscola, Sanilac & Huron Counties
TARGET = POP
H_FILE, P_FILE = "pums_mi01600_h.csv", "pums_mi01600_p.csv"   # that PUMA's records only

# OCCP major groups -> readable job titles for the schedule prompt
OCC_GROUPS = [
    (10, 440, "manager"), (500, 960, "business or finance worker"),
    (1005, 1240, "computer or mathematics worker"), (1305, 1560, "engineer or architect"),
    (1600, 1980, "scientist"), (2001, 2060, "social service worker"),
    (2100, 2180, "legal worker"), (2205, 2555, "teacher or education worker"),
    (2600, 2920, "arts, media or entertainment worker"),
    (3000, 3550, "doctor, nurse or health practitioner"),
    (3601, 3655, "healthcare support worker (aide, assistant)"),
    (3700, 3960, "police, firefighter or security worker"),
    (4000, 4160, "restaurant or food service worker"),
    (4200, 4255, "cleaner or groundskeeper"), (4330, 4655, "personal care worker"),
    (4700, 4965, "retail or sales worker"), (5000, 5940, "office or admin worker"),
    (6005, 6130, "farm worker"), (6200, 6950, "construction worker"),
    (7000, 7640, "repair or maintenance worker"), (7700, 8990, "factory or production worker"),
    (9005, 9760, "driver or warehouse worker"),
]
# settings where staying home is not an option (used for the 'sick' day and lockdowns)
ESSENTIAL = {"factory or production worker", "farm worker", "construction worker",
             "repair or maintenance worker",
             "doctor, nurse or health practitioner", "healthcare support worker (aide, assistant)",
             "police, firefighter or security worker", "driver or warehouse worker",
             "retail or sales worker", "restaurant or food service worker", "cleaner or groundskeeper"}

# ACS JWTRNS, zero-padded two-digit codes (2019 5-year PUMS)
COMMUTE = {"01": "drives a car or truck", "02": "takes the bus",
           "03": "takes the subway or elevated rail", "04": "takes a commuter train",
           "05": "takes the light rail or streetcar", "06": "takes a ferry",
           "07": "takes a taxi", "08": "rides a motorcycle", "09": "rides a bicycle",
           "10": "walks", "11": "works from home", "12": "uses another way to travel"}

def _job(occp):
    try: c = int(float(occp))
    except (TypeError, ValueError): return None
    for lo, hi, name in OCC_GROUPS:
        if lo <= c <= hi: return name
    return "worker"

def load(seed=0, target=TARGET):
    """Sample a 1:1 population from real PUMS records.

    Housing units are drawn as whole households using the household weight WGTP.
    Group-quarters residents (nursing homes, prisons, dorms) are drawn individually
    by person weight and placed in facilities, because they have no household weight
    and their living arrangement is what drives their risk.
    """
    rng = np.random.default_rng(seed)
    # household type + weight
    htype, hwt = {}, {}
    for row in csv.DictReader(open(DATA / H_FILE)):
        if row["PUMA"] in PUMAS:
            htype[row["SERIALNO"]] = row["TYPE"]
            hwt[row["SERIALNO"]] = float(row["WGTP"] or 0)

    hh = collections.defaultdict(list); gq = {"2": [], "3": []}
    for r in csv.DictReader(open(DATA / P_FILE)):
        if r["PUMA"] not in PUMAS: continue
        t = htype.get(r["SERIALNO"])
        if t is None: continue
        if t == "1": hh[r["SERIALNO"]].append(r)
        else: gq[t].append(r)

    # population shares straight from the data
    wt_hu = sum(float(m["PWGTP"] or 0) for v in hh.values() for m in v)
    wt_gq = {k: sum(float(m["PWGTP"] or 0) for m in v) for k, v in gq.items()}
    total = wt_hu + sum(wt_gq.values())
    n_gq = {k: int(round(target * v / total)) for k, v in wt_gq.items()}
    n_hu = target - sum(n_gq.values())

    people, hcount = [], 0
    serials = [s for s in hh if hwt.get(s, 0) > 0]
    w = np.array([hwt[s] for s in serials]); w = w / w.sum()
    while len(people) < n_hu:
        for i in rng.choice(len(serials), size=4000, p=w):
            for m in hh[serials[i]]:
                people.append((hcount, m, "home"))
            hcount += 1
            if len(people) >= n_hu: break
    people = people[:n_hu]

    # group quarters: facilities of a realistic size act as the resident's household
    FAC = {"2": (100, "institution"), "3": (150, "dorm")}
    for t, cnt in n_gq.items():
        if cnt <= 0 or not gq[t]: continue
        pw = np.array([float(m["PWGTP"] or 0) for m in gq[t]]); pw = pw / pw.sum()
        size, kind = FAC[t]
        picks = rng.choice(len(gq[t]), size=cnt, p=pw)
        for j, idx in enumerate(picks):
            if j % size == 0: hcount += 1
            people.append((hcount, gq[t][idx], kind))
    rng.shuffle(people)
    pop = _materialise(people, rng)
    return _add_habits(pop)

# Real-world rates for two habits the model otherwise gets badly wrong.
CHURCH_RATE = 0.21       # Michigan weekly attendance 33% (Pew Religious Landscape Study 2014)
                         # x 63% attending in person in Sept 2020 (Lifeway Research)
WEEKEND_IN_PERSON = 0.45 # chosen so ~31% of workers work an average weekend day (BLS ATUS 2018)
WEEKEND_OTHER = 0.15

def _add_habits(pop, seed=20201118):
    """Church attendance (by household: families go together) and regular weekend work.
    Drawn from a SEPARATE random stream so the sampled population is unchanged."""
    r = np.random.default_rng(seed)
    hid = pop["hid"]
    church_hh = r.random(int(hid.max()) + 1) < CHURCH_RATE
    pop["church"] = church_hh[hid] & (pop["lives"] == "home")
    p_we = np.where(pop["essential"], WEEKEND_IN_PERSON, WEEKEND_OTHER)
    pop["weekend_work"] = pop["employed"] & (r.random(len(hid)) < p_we)
    return pop

def _materialise(raw, rng):
    n = len(raw)
    hid = np.empty(n, np.int64)
    age = np.empty(n, np.int16); sex = np.empty(n, np.int8)
    job = [None]*n; commute = [None]*n; hours = np.zeros(n); jwmnp = np.zeros(n)
    student = np.zeros(n, bool); employed = np.zeros(n, bool); essential = np.zeros(n, bool)
    grade = np.zeros(n, np.int8)            # ACS SCHG: 1 preschool, 2 kindergarten, 3-14 grades 1-12, 15 college, 16 graduate
    arrive = np.full(n, -1.0); depart = np.full(n, -1.0)   # minutes after midnight
    setting = []
    for i, (h, m, kind) in enumerate(raw):
        hid[i] = h; setting.append(kind)
        age[i] = int(float(m["AGEP"] or 0)); sex[i] = int(float(m["SEX"] or 1))
        esr = (m["ESR"] or "").strip()
        employed[i] = esr in {"1", "2", "4", "5"}
        sch = (m["SCH"] or "").strip()
        student[i] = sch in {"2", "3"} and age[i] < 25
        try: grade[i] = int(float(m["SCHG"] or 0)) if student[i] else 0
        except ValueError: pass
        j = _job(m["OCCP"]) if employed[i] else None
        job[i] = j; essential[i] = bool(j and j in ESSENTIAL)
        commute[i] = COMMUTE.get((m["JWTRNS"] or "").strip().zfill(2), None) if employed[i] else None
        try: hours[i] = float(m["WKHP"] or 0)
        except ValueError: pass
        try: jwmnp[i] = float(m["JWMNP"] or 0)
        except ValueError: pass
        # JWAP/JWDP are 5-minute bins from midnight (code 85 = 7:00am)
        for key, arr in (("JWAP", arrive), ("JWDP", depart)):
            try:
                c = int(float(m[key] or 0))
                if c > 0: arr[i] = (c - 1) * 5
            except (ValueError, TypeError): pass
    return dict(n=n, hid=hid, age=age, sex=sex, job=job, commute=commute,
                hours=hours, commute_min=jwmnp, student=student, grade=grade,
                employed=employed, essential=essential,
                arrive=arrive, depart=depart,
                lives=np.array(setting))        # home / institution / dorm
