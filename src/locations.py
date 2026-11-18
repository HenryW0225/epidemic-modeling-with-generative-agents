"""Put every agent in the county in specific places.

Each place has a type, and each type has its own transmission risk (see sim.py and
results/risk_values.json). People mix with whoever is in the same place at the same time.
The county's establishments, shops and schools are in counties/<county>/data/locations.json.

    home        households as in the ACS; dorm and group-home residents in rooms of 2
    care home   one place per institution's residents aged 65+, plus nursing staff on shift; its younger residents
                (about half: group homes, jails and the like) have their own place of the same kind, without staff
    work        teams of up to 10 at employers drawn from County Business Patterns sizes
    healthcare  teams of up to 10: doctors, nurses and aides who are not care-home staff
    school      the county's public schools (NCES), by grade served; classrooms of the NCES
                average size (21 up to grade 5, 27 from grade 6); students plus education workers
    shop        each person's usual shop or restaurant, chosen in proportion to the establishment's
                staff size (CBP), plus the people who work there
    gathering   time with others away from home: groups of about 7 from the same neighbourhood (sim.py)
    church      churchgoers' Sunday-morning time with others: their neighbourhood's congregation
    car         shared commutes: vehicles of each ACS travel mode's size (carpool 2, bus 30)
"""
import json
import numpy as np
from county import DATA

LOC = json.loads((DATA / "locations.json").read_text())

HOME, CARE, WORK, HEALTH, SCHOOL, SHOP, GATHER, CHURCH, CAR = range(9)
PLACES = ["home", "care home", "work", "healthcare", "school", "shop", "gathering", "church", "car"]

TEAM = 10                    # most people work closely with about 10 others; most of the county's
                             # establishments have fewer than 10 employees anyway (CBP 2020: 79% in
                             # Sanilac, 76% in Huron)
CLASS_PRIMARY = 21           # NCES average class size, public elementary (Digest 2018, 2011-12 survey): up to grade 5
CLASS_SECONDARY = 27         # NCES average class size, public secondary (same source): grade 6 and up
STAFF_PER_RESIDENT = 3.8 * 7 / (8 * 5)   # 3.8 nursing hours per resident-day (CMS PBJ, via MedPAC),
                                         # worked as 8-hour shifts, 5 days a week
SHOP_JOBS = {"retail or sales worker", "restaurant or food service worker"}
SCHOOL_JOBS = {"teacher or education worker"}
HEALTH_JOBS = {"doctor, nurse or health practitioner", "healthcare support worker (aide, assistant)"}

# how many people share your vehicle on the commute, by ACS mode
VEHICLE = {"drives a car or truck": 1, "takes the bus": 30,
           "takes the subway or elevated rail": 40, "takes a commuter train": 40,
           "takes the light rail or streetcar": 30, "takes a ferry": 40,
           "takes a taxi": 2, "rides a motorcycle": 1, "rides a bicycle": 1,
           "walks": 1, "works from home": 0, "uses another way to travel": 2}
WFH = "works from home"

class _Places:
    """Hands out global place ids and remembers each one's type."""
    def __init__(self): self.types = []
    def new(self, kind, k=1):
        start = len(self.types); self.types += [kind] * k
        return start + np.arange(k)

def _chunks(members, size, rng):
    """Split a group into consecutive chunks of at most `size`, as evenly as possible."""
    members = rng.permutation(members)
    k = max(1, int(np.ceil(len(members) / size)))
    return np.array_split(members, k)

def assign(pop, rng):
    n = len(pop["age"])
    age = np.asarray(pop["age"]); hid = np.asarray(pop["hid"]).astype(np.int64)
    lives = np.asarray(pop["lives"]); job = np.asarray(pop["job"])
    employed = np.asarray(pop["employed"], bool); student = np.asarray(pop["student"], bool)
    P = _Places()

    # ---- homes ----
    home = np.full(n, -1, np.int64)
    m = lives == "home"
    u, inv = np.unique(hid[m], return_inverse=True)
    home[m] = P.new(HOME, len(u))[inv]
    for h in np.unique(hid[lives == "dorm"]):                    # rooms of 2
        for room in _chunks(np.flatnonzero(hid == h), 2, rng):
            home[room] = P.new(HOME)[0]
    # institutions: the ACS does not say which kind, so residents 65+ are the nursing home (with nursing staff) and
    # younger residents, whom the prompt calls residents of a residential group facility, have their own facility.
    # Both are care-home places (the home rate, not part of the household calibration: they are not households)
    fac_place, residents = [], []
    for h in np.unique(hid[lives == "institution"]):
        members = np.flatnonzero(hid == h)
        old, young = members[age[members] >= 65], members[age[members] < 65]
        if len(old):
            f = P.new(CARE)[0]; home[old] = f; fac_place.append(f); residents.append(len(old))
        if len(young):
            home[young] = P.new(CARE)[0]
    fac_place, residents = np.array(fac_place, np.int64), np.array(residents)
    assert (home >= 0).all()

    # ---- who works where ----
    wfh = np.array([c == WFH for c in pop["commute"]]) & employed
    onsite = employed & ~wfh
    work = np.where(wfh, home, -1)                               # working from home = at home
    shop_w = onsite & np.isin(job, list(SHOP_JOBS))
    school_w = onsite & np.isin(job, list(SCHOOL_JOBS))
    health_pool = np.flatnonzero(onsite & np.isin(job, list(HEALTH_JOBS)))
    n_staff = min(len(health_pool), int(round(residents.sum() * STAFF_PER_RESIDENT))) if len(fac_place) else 0
    staff = rng.choice(health_pool, n_staff, replace=False)
    if n_staff: work[staff] = fac_place[rng.choice(len(fac_place), n_staff, p=residents / residents.sum())]
    health = np.setdiff1d(health_pool, staff)
    for team in _chunks(health, TEAM, rng):
        work[team] = P.new(HEALTH)[0]

    # everyone else on site: real establishment sizes, split into teams of at most TEAM
    other = np.flatnonzero(onsite & ~shop_w & ~school_w & (work < 0))
    bands = LOC["workplace_bands"]
    sizes = np.array([(b["lo"] + b["hi"]) / 2.0 for b in bands])
    probs = np.array([b["count"] for b in bands], float); probs /= probs.sum()
    other = rng.permutation(other); i = 0
    while i < len(other):
        s = int(max(1, round(rng.choice(sizes, p=probs))))
        for team in np.array_split(other[i:i + s], max(1, int(np.ceil(min(s, len(other) - i) / TEAM)))):
            work[team] = P.new(WORK)[0]
        i += s

    # ---- schools: each student goes to a school that serves their grade (chosen by enrolment),
    # then into a classroom with students of the same grade ----
    school = home.copy()                                         # no classroom: school time at home
    sch = LOC["schools"]
    grade = np.asarray(pop["grade"]).astype(int) - 2             # ACS SCHG -> school grade: -1 pre-K, 0 K, 1-12
    grade = np.where(grade < -1, np.clip(age - 5, -1, 12), grade) # missing grade: from age
    pupil = student & (lives != "institution")                  # institution residents never go to school
    kid = np.flatnonzero(pupil & (grade <= 12)); coll = np.flatnonzero(pupil & (grade > 12))
    which = np.full(len(kid), -1)
    for g in np.unique(grade[kid]):
        m = np.flatnonzero(grade[kid] == g)
        ok = [j for j, x in enumerate(sch) if x["lo"] <= g <= x["hi"]]
        w = np.array([sch[j]["enrollment"] for j in ok], float)
        which[m] = np.array(ok)[rng.choice(len(ok), len(m), p=w / w.sum())]
    classes = []
    for sc in range(len(sch)):
        for g in np.unique(grade[kid][which == sc]):
            grp = kid[(which == sc) & (grade[kid] == g)]
            size = CLASS_PRIMARY if g <= 5 else CLASS_SECONDARY
            for c in np.array_split(rng.permutation(grp), max(1, int(np.ceil(len(grp) / size)))):
                cid = P.new(SCHOOL)[0]; school[c] = cid; classes.append(cid)
    for c in _chunks(coll, CLASS_SECONDARY, rng):                # college students: classes of 27
        if len(c):
            cid = P.new(SCHOOL)[0]; school[c] = cid; classes.append(cid)
    teachers = np.flatnonzero(school_w)                         # spread across classrooms
    work[teachers] = np.array(classes)[rng.permutation(len(teachers)) % len(classes)]

    # ---- shops: each establishment's size from CBP (retail + food service, establishments by
    # employment class; the few whose class CBP withholds sit just above the largest published one).
    # A person's usual shop or restaurant is chosen in proportion to staff size, so a big store
    # serves more people; shop and restaurant staff work in one, chosen the same way ----
    size = np.concatenate([np.full(b["count"], (b["lo"] + b["hi"]) / 2.0) for b in LOC["shop_bands"]])
    assert len(size) == LOC["shop_establishments"]
    shops = P.new(SHOP, len(size))
    w = size / size.sum()
    shop = shops[rng.choice(len(shops), n, p=w)]
    work[shop_w] = shops[rng.choice(len(shops), int(shop_w.sum()), p=w)]

    # ---- commuting: group size and daily exposure minutes from ACS ----
    veh = np.array([VEHICLE.get(c if isinstance(c, str) else "", 1) for c in pop["commute"]])
    veh = np.where(employed, veh, 0)
    mins = np.asarray(pop["commute_min"], float) * 2.0          # round trip
    mins = np.where((veh > 1) & (mins > 0), mins, 0.0)          # alone in a car = no contact
    # people who share a ride ride with others using the same mode, in vehicles of that
    # mode's size (2 for a taxi or another way, 30 for a bus, 40 for a train)
    transit = np.full(n, -1, np.int64)
    modes = np.array([c if isinstance(c, str) else "" for c in pop["commute"]])
    for mode in np.unique(modes[veh > 1]):
        riders = np.flatnonzero((veh > 1) & (modes == mode))
        for car in _chunks(riders, VEHICLE[mode], rng):
            transit[car] = P.new(CAR)[0]

    assert (work[onsite] >= 0).all() and (work[wfh] == home[wfh]).all()
    return dict(home=home, work=work, school=school, shop=shop, transit=transit,
                transit_min=mins, vehicle=veh, wfh=wfh, care_staff=np.isin(np.arange(n), staff),
                place_type=np.array(P.types, np.int8), n_places=len(P.types))
