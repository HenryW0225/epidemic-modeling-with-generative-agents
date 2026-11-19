"""The county's population from real ACS 2015-19 PUMS microdata.

Each simulated person is an actual anonymised Census record: age, sex, occupation,
employment status, hours, commute mode and time, school enrolment, difficulty doing errands
alone, and whether the household has a car. We sample
whole HOUSEHOLDS so that who-lives-with-whom stays realistic, which matters because
household transmission is the largest single setting. The PUMS area is three counties (Tuscola,
Sanilac, Huron), so the household weights are first adjusted to the county's own 2020 Census
profile (census_weights).
"""
import csv, collections
import numpy as np
from county import POP, VOTE, CENSUS, SHARED as DATA   # 2020 Census population and profile; the PUMS files are Michigan-wide inputs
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
    htype, hwt, hveh, hinfo = {}, {}, {}, {}
    for row in csv.DictReader(open(DATA / H_FILE)):
        if row["PUMA"] in PUMAS:
            htype[row["SERIALNO"]] = row["TYPE"]
            hwt[row["SERIALNO"]] = float(row["WGTP"] or 0)
            hveh[row["SERIALNO"]] = (row["VEH"] or "").strip()      # vehicles available
            # household income in 2019 dollars (HINCP x ADJINC / 1e6), and farm: sales of farm products of $1,000
            # or more a year (AGS 3-6), the USDA's definition of a farm
            inc = row["HINCP"].strip() if row["HINCP"] else ""
            hinfo[row["SERIALNO"]] = (float(inc) * float(row["ADJINC"]) / 1e6 if inc else np.nan,
                                      (row["AGS"] or "").strip() in {"3", "4", "5", "6"})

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
    # expected group-quarters residents under 18 and 65+ in the county, left out of the household targets
    gq_young = sum(POP * wt_gq[k] / total * _share(gq[k], lambda a: a < 18) for k in gq if gq[k])
    gq_old = sum(POP * wt_gq[k] / total * _share(gq[k], lambda a: a >= 65) for k in gq if gq[k])
    w = census_weights([hh[s] for s in serials], np.array([hwt[s] for s in serials]), POP * wt_hu / total, gq_young, gq_old)
    w = w / w.sum()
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
    pop = _materialise(people, rng, hveh, hinfo)
    return _add_habits(pop)

def _share(records, test):
    """Person-weighted share of PUMS records whose age passes test."""
    wt = np.array([float(m["PWGTP"] or 0) for m in records]); age = np.array([int(float(m["AGEP"] or 0)) for m in records])
    return float(wt[test(age)].sum() / wt.sum())

def census_weights(households, w, n_people, gq_young, gq_old):
    """The PUMS household weights tilted so the expected households match the county's 2020 Census (county.json
    census_2020): the number of households, residents under 18 and 65+, households with children under 18, and
    households of one person aged 65+. Exponential tilting, the raking form of calibration weighting (Deville and
    Sarndal 1992), solved by Newton's method: each weight is multiplied by exp(x . lambda), so a household's weight
    changes only through these five things about it."""
    ages = [np.array([int(float(m["AGEP"] or 0)) for m in h]) for h in households]
    X = np.array([[1.0, len(a), (a < 18).sum(), (a >= 65).sum(), float((a < 18).any()), float(len(a) == 1 and a[0] >= 65)]
                  for a in ages])
    T = CENSUS
    target = np.array([T["households"], n_people, T["under18"] * POP - gq_young, T["age65"] * POP - gq_old,
                       T["with_children"] * T["households"], T["alone65"] * T["households"]])
    w = w * target[0] / w.sum(); lam = np.zeros(X.shape[1])
    for _ in range(100):
        wt = w * np.exp(X @ lam); f = wt @ X - target
        if np.max(np.abs(f / target)) < 1e-10: return wt
        lam -= np.linalg.solve(X.T @ (X * wt[:, None]), f)
    raise RuntimeError("census weights did not converge")

# Real-world rates for two habits the model otherwise gets badly wrong.
# changed on 2026-11-12 from 0.21 (Michigan weekly attendance 33%, Pew Religious Landscape Study 2014, x 63% attending
# in person in Sept 2020, Lifeway Research): the time-use diaries of the same autumn put people at a place of worship
# on 12% of Sundays in non-metropolitan areas (ATUS Sep 1 - Nov 17 2020, 84 Sundays, 95% range 6-19%), and asking
# people how often they attend gives well above what diaries record
CHURCH_RATE = 0.12
# regular weekend work: chosen so about 35% of workers work on an average weekend day, as in the fall 2020 diaries
# (ATUS Sep 1-Nov 17 2020, non-metropolitan: 35%, 95% range 24-47%), given how the schedules spread a 6-day week
# (99% of weekend workers work Saturday, 38% Sunday); the earlier 0.45 and 0.15 gave 24% (2026-11-14)
WEEKEND_IN_PERSON = 0.66
WEEKEND_OTHER = 0.22
# how college students took their classes in fall 2020 (IPEDS Fall Enrollment 2020, all degree-granting
# institutions: 46% exclusively distance education, 28% some, 26% none)
COLLEGE_MODE = ["takes all their classes online", "takes some classes online and some in person",
                "takes their classes in person"]
COLLEGE_SHARE = [0.46, 0.28, 0.26]

def _add_habits(pop, seed=20201118):
    """Church attendance (by household: families go together) and regular weekend work.
    Drawn from a SEPARATE random stream so the sampled population is unchanged."""
    r = np.random.default_rng(seed)
    hid = pop["hid"]
    church_hh = r.random(int(hid.max()) + 1) < CHURCH_RATE
    pop["church"] = church_hh[hid] & (pop["lives"] == "home")
    p_we = np.where(pop["essential"], WEEKEND_IN_PERSON, WEEKEND_OTHER)
    pop["weekend_work"] = pop["employed"] & (r.random(len(hid)) < p_we)
    pop["caution"] = _caution(hid, pop["lives"])
    college = pop["student"] & (pop["grade"] >= 15)
    mode = np.random.default_rng(20201015).choice(len(COLLEGE_MODE), size=len(hid), p=COLLEGE_SHARE)   # own stream
    pop["college_mode"] = np.where(college, mode, -1).astype(np.int8)
    return pop

# How much people kept away from others this autumn. Gallup Panel, Oct 19 - Nov 1 2020 (2,985 US adults): "thinking
# about everything you've done in the past 24 hours, which of the following comes closest to describing your in-person
# contact with people outside your household?" Gallup reports it by party, the largest difference between Americans
# that autumn, so the county's mix weights the Republican and Democratic answers by its 2020 presidential vote.
CAUTION = ["completely isolated", "mostly isolated", "partially isolated", "isolated a little",
           "made no attempt to isolate"]
# the answers as Gallup worded them (Gallup, "Americans Rapidly Answering the Call to Isolate", March 2020)
CAUTION_ANSWER = ["completely isolated, having no in-person contact with people outside their household",
                  "mostly isolated, having very little in-person contact with people outside their household",
                  "partially isolated, having some in-person contact with people outside their household",
                  "isolated a little, still having a fair amount of in-person contact with people outside their household",
                  "not made any attempt to isolate from people outside their household"]
GALLUP = {"rep": [3, 17, 29, 18, 32], "dem": [13, 35, 30, 16, 7]}     # percent, in CAUTION order

def caution_mix():
    r = VOTE["trump"] / (VOTE["trump"] + VOTE["biden"])
    m = r * np.array(GALLUP["rep"], float) + (1 - r) * np.array(GALLUP["dem"], float)
    return m / m.sum()

def _caution(hid, lives):
    """Each household's caution (index into CAUTION), shared by its members as church going is; group-home
    residents, who are not a household, each their own; -1 in institutions. Own random streams, so everything
    drawn before is unchanged."""
    draw = np.random.default_rng(20201019).choice(len(CAUTION), size=int(hid.max()) + 1, p=caution_mix())
    own = np.random.default_rng(20201020).choice(len(CAUTION), size=len(hid), p=caution_mix())
    return np.select([lives == "home", lives == "dorm"], [draw[hid], own], -1).astype(np.int8)

def _int(v, default=-1):
    try: return int(float(v))
    except (TypeError, ValueError): return default

def _materialise(raw, rng, hveh, hinfo=None):
    n = len(raw); hinfo = hinfo or {}
    # added for the real places and the fuller profile (2026-11-17): the record's own relationship to the
    # householder (RELSHIPP), class of worker (COW), industry (INDP), people in the car to work (JWRIP), public or
    # private school (SCH), place of work area (POWPUMA, POWSP), household income and farm
    serial = [None] * n; relship = np.full(n, -1); cow = np.zeros(n, np.int8); indp = np.full(n, -1)
    jwrip = np.zeros(n, np.int8); sch_type = np.zeros(n, np.int8); powpuma = [""] * n
    hinc = np.full(n, np.nan); farm = np.zeros(n, bool)
    hid = np.empty(n, np.int64)
    age = np.empty(n, np.int16); sex = np.empty(n, np.int8)
    job = [None]*n; commute = [None]*n; hours = np.zeros(n); jwmnp = np.zeros(n)
    student = np.zeros(n, bool); employed = np.zeros(n, bool); essential = np.zeros(n, bool)
    grade = np.zeros(n, np.int8)            # ACS SCHG: 1 preschool, 2 kindergarten, 3-14 grades 1-12, 15 college, 16 graduate
    arrive = np.full(n, -1.0)                       # minutes after midnight
    # ACS DOUT: "because of a physical, mental, or emotional condition, does this person have difficulty doing
    # errands alone such as visiting a doctor's office or shopping?" (age 15+); VEH 0: the household has no vehicle
    errands = np.zeros(n, bool); no_car = np.zeros(n, bool)
    setting = []
    for i, (h, m, kind) in enumerate(raw):
        hid[i] = h; setting.append(kind)
        serial[i] = m["SERIALNO"] + ":" + m["SPORDER"]; relship[i] = _int(m.get("RELSHIPP"))
        cow[i] = max(_int(m.get("COW"), 0), 0); indp[i] = _int(m.get("INDP")); jwrip[i] = max(_int(m.get("JWRIP"), 0), 0)
        sch_type[i] = max(_int(m.get("SCH"), 0), 0)
        powpuma[i] = (m.get("POWPUMA") or "").strip() if (m.get("POWSP") or "").strip() in ("026", "26") else (
            "outside Michigan" if (m.get("POWSP") or "").strip() else "")
        if kind == "home" and m["SERIALNO"] in hinfo: hinc[i], farm[i] = hinfo[m["SERIALNO"]]
        errands[i] = (m.get("DOUT") or "").strip() == "1"
        no_car[i] = kind == "home" and hveh.get(m["SERIALNO"]) == "0"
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
        # JWAP, time of arrival at work: code c is the bin starting at minute (c - 1) * 5, except that codes 7, 10 and
        # 21 are 10-minute bins (PUMS data dictionary 2015-2019: 001 = 12:00-12:04 a.m., 007 = 12:30-12:39 a.m.,
        # 082 = 7:00-7:04 a.m., 285 = 11:55-11:59 p.m.). Corrected 2026-11-18: it was (c - 1) * 5, 15 minutes early
        try:
            c = int(float(m["JWAP"] or 0))
            if c > 0: arrive[i] = (c - 1) * 5 + (0 if c <= 7 else 5 if c <= 10 else 10 if c <= 21 else 15)
        except (ValueError, TypeError): pass
    return dict(n=n, hid=hid, age=age, sex=sex, job=job, commute=commute,
                hours=hours, commute_min=jwmnp, student=student, grade=grade,
                employed=employed, essential=essential,
                arrive=arrive, errands_difficulty=errands, no_car=no_car,
                lives=np.array(setting),        # home / institution / dorm
                serial=np.array(serial), relship=relship, cow=cow, indp=indp, jwrip=jwrip, sch_type=sch_type,
                powpuma=np.array(powpuma), hinc=hinc, farm=farm)
