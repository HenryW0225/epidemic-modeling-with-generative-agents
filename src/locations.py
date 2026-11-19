"""Put every resident in real places for one run.

Fixed in every run (saved with the population by src/schedules/places.py, the places the schedules were written for):
each person's home block, work block and school. Drawn anew in each run from its seed: the details no data gives.

    home        households in their 2020 Census block; group-home residents in rooms of 2
    care home   a nursing facility's residents with its nursing staff (3.8 nursing hours per resident-day, CMS payroll
                data via MedPAC, worked as 8-hour shifts 5 days a week: 0.665 staff per resident); staff are the county's
                nursing-care workers whose job is in that block, the rest staff we do not simulate. Other institutions'
                residents together, without staff
    work        the work block (LODES 2019): its jobs in teams of up to 10 (most people work closely with about 10
                others), the residents who work there spread over the teams in a random order; the rest of each team
                are coworkers we do not simulate (they live outside the county). Farmers on their farm, and the
                self-employed who work where they live, work at home
    healthcare  clinics and hospitals: blocks with health-care jobs (LODES), nursing facilities apart. Staff in teams of up
                to 10 as at work; a patient (M) joins one team of the clinic their household goes to that day
    school      classrooms by school and grade, of the NCES average size (21 to grade 5, 27 from grade 6), with the
                school's teachers; classes outside the county (and at college) are filled up with classmates we do not
                simulate
    store, restaurant, recreation
                the county's blocks with retail, food-service, and arts and recreation jobs (LODES 2019); a household picks one
                of each kind for the day, bigger and nearer more likely (Huff 1963: jobs / miles^2), and the people
                there meet as in sim.py. Their staff are the residents whose job is in that block and that industry
    gathering   social groups of about 15 people (the "sympathy group" of people seen regularly: Sutcliffe et al.
                2012): whole households, gathered around a first one with a chance that falls with distance rank (rank
                friendship, Liben-Nowell et al. 2005). A visit (V) is to one household of the group, at its home, with
                whoever of it is home; a gathering (G) is the group's members out together
    church      congregations of about 70 (the median US congregation, National Congregations Study), the churchgoing
                households of one ZIP code area
    car         shared rides to work: as many in the car as the ACS says (JWRIP), with others going to the same work
                block, the seats left with riders we do not simulate; bus riders 30 to a bus
People we do not simulate are taken to be as infectious as the county's own people doing the same thing at that time
(workers for coworkers, staff and riders; students for classmates): sim.py.
"""
import json
import numpy as np
from county import DATA

HOME, CARE, WORK, HEALTH, SCHOOL, STORE, FOOD, GATHER, CHURCH, REC, CAR = range(11)
PLACES = ["home", "care home", "work", "healthcare", "school", "store", "restaurant", "gathering", "church",
          "recreation", "car"]
TEAM = 10
CLASS_PRIMARY, CLASS_SECONDARY = 21, 27       # NCES average class size (Digest 2018, 2011-12 survey): to grade 5, from 6
STAFF_PER_RESIDENT = 3.8 * 7 / (8 * 5)
SOCIAL_GROUP = 15
CONGREGATION = 70
HUFF_POWER, MIN_MILES = 2.0, 0.5              # Huff (1963); distances under half a mile count as half a mile
VIRT_WORKER, VIRT_STUDENT = 1, 2              # whom an unsimulated member is as infectious as
# the places people go to (schedule letter -> LODES sector of the jobs that make the place, place type) and the ACS
# industries (INDP) of the residents who staff them
VENUES = {"store": ("CNS07", STORE), "restaurant": ("CNS18", FOOD), "recreation": ("CNS17", REC),
          "medical": ("CNS16", HEALTH)}
STAFF = {"store": (4670, 5790), "restaurant": (8680, 8690), "recreation": (8561, 8590), "medical": (7970, 8192)}
NURSING, EDUCATION = (8270, 8290), (7860, 7890)
# a venue's staff are marked by POOL offset + venue index (sim.py turns a venue's people into pairs or groups)
PLACE_POOL = {"store": 1_000_000, "restaurant": 2_000_000, "recreation": 3_000_000}
TEACHERS = {"teacher or education worker"}
# people in the vehicle to work, by ACS mode, for modes other than the car (the car: JWRIP)
VEHICLE = {"takes the bus": 30, "takes the subway or elevated rail": 40, "takes a commuter train": 40,
           "takes the light rail or streetcar": 30, "takes a ferry": 40, "takes a taxi": 2, "uses another way to travel": 2}

def load():
    return json.loads((DATA / "places.json").read_text())

def miles(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(np.minimum(a, 1.0)))

class _Places:
    """Hands out place ids, with each one's type and its members we do not simulate."""
    def __init__(self): self.types, self.virt, self.vkind = [], [], []
    def new(self, kind, k=1, virt=0, vkind=0):
        start = len(self.types)
        self.types += [kind] * k; self.virt += [virt] * k; self.vkind += [vkind] * k
        return start + np.arange(k)
    def set_virt(self, pid, v, vk):
        self.virt[pid] = int(max(v, 0)); self.vkind[pid] = vk

def _inrange(code, rng_):
    return (code >= rng_[0]) & (code <= rng_[1])

def _teams(P, members, jobs, kind, rng, vk=VIRT_WORKER, keep_empty=False):
    """Residents `members` at a place with `jobs` jobs: ceil(jobs / TEAM) teams of equal size, the residents spread
    over them in turn in a random order, the rest of each team unsimulated. Teams with no resident are left out unless
    keep_empty (a clinic's teams, which patients join). Returns each member's team place and the team ids."""
    jobs = max(int(jobs), len(members), 1)
    k = int(np.ceil(jobs / TEAM)); size = jobs / k
    slot = rng.permutation(np.arange(len(members)) % k)
    used = np.arange(k) if keep_empty else np.unique(slot)
    ids = P.new(kind, len(used))
    for t, pid in zip(used, ids):
        P.set_virt(pid, round(size) - int((slot == t).sum()), vk)
    return ids[np.searchsorted(used, slot)], ids

def assign(pop, rng, P=None):
    """Every resident's places for one run (rng: the run's own random stream)."""
    P = P or load(); PL = _Places()
    n = len(pop["age"]); age = np.asarray(pop["age"]); lives = np.asarray(pop["lives"])
    hid = np.asarray(pop["hid"]).astype(np.int64); indp = np.asarray(pop["indp"])
    home_block = np.asarray(pop["place_home_block"]); work_block = np.asarray(pop["place_work_block"])
    self_emp = np.asarray(pop["place_self_employed"], bool); school_of = np.asarray(pop["place_school"])
    employed = np.asarray(pop["employed"], bool); job = np.asarray(pop["job"])
    commute = np.asarray(pop["commute"]); wfh = employed & (commute == "works from home")
    B, WB, S = P["blocks"], P["work_blocks"], P["schools"]
    blat = {b: v["lat"] for b, v in B.items()}; blon = {b: v["lon"] for b, v in B.items()}

    # ---- homes: households; group homes in rooms of 2; each institution its own place
    home = np.full(n, -1, np.int64); hh = np.full(n, -1, np.int64)
    m = lives == "home"
    u, inv = np.unique(hid[m], return_inverse=True)
    home[m] = PL.new(HOME, len(u))[inv]
    for g in np.unique(home_block[lives == "dorm"]):              # rooms of 2 in each group home
        mem = rng.permutation(np.flatnonzero((lives == "dorm") & (home_block == g)))
        for room in np.array_split(mem, max(1, int(np.ceil(len(mem) / 2)))):
            home[room] = PL.new(HOME)[0]
    care = {}                                                    # nursing facility block -> place
    for g in np.unique(home_block[lives == "institution"]):
        mem = np.flatnonzero((lives == "institution") & (home_block == g))
        for old in (True, False):
            sub = mem[(age[mem] >= 65) == old]
            if len(sub):
                pid = PL.new(CARE)[0]; home[sub] = pid
                if old: care[g] = (pid, len(sub))
    assert (home >= 0).all()
    _, hh = np.unique(home, return_inverse=True)                 # household (or room, or facility) index
    n_hh = int(hh.max()) + 1
    hh_block = np.empty(n_hh, object); hh_block[hh] = home_block
    hlat = np.array([blat[b] for b in hh_block]); hlon = np.array([blon[b] for b in hh_block])
    in_house = np.zeros(n_hh, bool); in_house[hh[lives == "home"]] = True
    in_house[hh[lives == "dorm"]] = True

    # ---- work
    work = np.full(n, -1, np.int64)
    work[wfh] = home[wfh]                                        # working from home is time at home
    at_home = self_emp & ~wfh & (work_block == home_block)      # farmers on their farm, and the self-employed
    work[at_home] = home[at_home]                                # whose commute is 5 minutes or less (places.py)
    staff_of = np.full(n, -1, np.int64)                          # venue pool a resident staffs (store, restaurant...)
    todo = employed & (work < 0) & (work_block != "")
    # nursing staff: nursing-care workers whose job is in a facility's block
    for g, (pid, res) in care.items():
        st = np.flatnonzero(todo & (work_block == g) & _inrange(indp, NURSING))
        work[st] = pid; todo[st] = False
        PL.set_virt(pid, round(res * STAFF_PER_RESIDENT) - len(st), VIRT_WORKER)
    # teachers: education workers whose job is within a mile and a half of a school, in its classrooms (below)
    slat = np.array([s["lat"] for s in S]); slon = np.array([s["lon"] for s in S])
    teach = np.full(n, -1)
    for i in np.flatnonzero(todo & np.isin(job, list(TEACHERS)) & _inrange(indp, EDUCATION)):
        w = WB[work_block[i]]; d = miles(w["lat"], w["lon"], slat, slon); j = int(np.argmin(d))
        if d[j] < 1.5: teach[i] = j; todo[i] = False
    # venues: the county's blocks with jobs of each kind
    venues = {}
    nursing_blocks = {g for g in care}
    for kind, (sector, ptype) in VENUES.items():
        vb = [w for w, v in WB.items() if w.startswith(P["fips"]) and v["jobs"].get(sector, 0) > 0
              and not (kind == "medical" and w in nursing_blocks)]
        jobs = np.array([WB[w]["jobs"][sector] for w in vb], float)
        vlat = np.array([WB[w]["lat"] for w in vb]); vlon = np.array([WB[w]["lon"] for w in vb])
        d = np.maximum(miles(hlat[:, None], hlon[:, None], vlat[None, :], vlon[None, :]), MIN_MILES)
        wgt = jobs[None, :] / d ** HUFF_POWER
        cdf = np.cumsum(wgt / wgt.sum(1, keepdims=True), 1).astype(np.float32)
        venues[kind] = dict(blocks=vb, jobs=jobs, cdf=cdf, index={w: k for k, w in enumerate(vb)})
    # medical: staff teams per clinic; store, restaurant, recreation: staff join the pool of their block
    med = venues["medical"]; med["teams"] = []
    for k, w in enumerate(med["blocks"]):
        st = np.flatnonzero(todo & (work_block == w) & _inrange(indp, STAFF["medical"]))
        team, ids = _teams(PL, st, med["jobs"][k], HEALTH, rng, keep_empty=True)
        work[st] = team; todo[st] = False; med["teams"].append(ids)
    for kind in ("store", "restaurant", "recreation"):
        idx = venues[kind]["index"]
        for i in np.flatnonzero(todo & _inrange(indp, STAFF[kind])):
            k = idx.get(work_block[i])
            if k is not None: staff_of[i] = PLACE_POOL[kind] + k; todo[i] = False
    # everyone else: teams of up to 10 at their work block, filled up with unsimulated coworkers
    rest = np.flatnonzero(todo)
    for w in np.unique(work_block[rest]):
        mem = rest[work_block[rest] == w]
        team, _ = _teams(PL, mem, WB[w]["jobs"]["C000"], WORK, rng)
        work[mem] = team
    work_slot = work.copy()                                      # W -> this place, or the venue pool (staff_of)

    # ---- schools: classrooms by school and grade; teachers spread over their school's classrooms
    school = np.full(n, -1, np.int64)
    grade = np.asarray(pop["grade"]).astype(int) - 2
    grade = np.where(grade < -1, np.clip(age - 5, -1, 12), grade)
    rooms = {}
    for sc in np.unique(school_of[school_of >= 0]):
        out_of_county = S[sc]["county"] != P["fips"]
        for g in np.unique(grade[school_of == sc]):
            mem = rng.permutation(np.flatnonzero((school_of == sc) & (grade == g)))
            size = CLASS_PRIMARY if g <= 5 else CLASS_SECONDARY
            for c in np.array_split(mem, max(1, int(np.ceil(len(mem) / size)))):
                pid = PL.new(SCHOOL)[0]; school[c] = pid; rooms.setdefault(sc, []).append(pid)
                if out_of_county: PL.set_virt(pid, size - len(c), VIRT_STUDENT)
    for g in np.unique(grade[school_of == -2]):                  # private schools outside the county, by grade
        mem = rng.permutation(np.flatnonzero((school_of == -2) & (grade == g)))
        size = CLASS_PRIMARY if g <= 5 else CLASS_SECONDARY
        for c in np.array_split(mem, max(1, int(np.ceil(len(mem) / size)))):
            pid = PL.new(SCHOOL)[0]; school[c] = pid; PL.set_virt(pid, size - len(c), VIRT_STUDENT)
    coll = np.flatnonzero(np.asarray(pop["student"], bool) & (np.asarray(pop["grade"]) >= 15) & (lives != "institution"))
    school[coll] = PL.new(SCHOOL, len(coll), virt=CLASS_SECONDARY - 1, vkind=VIRT_STUDENT)   # college: classmates elsewhere
    for i in np.flatnonzero(teach >= 0):
        r = rooms.get(int(teach[i]))
        if r: work[i] = work_slot[i] = r[int(rng.integers(len(r)))]
        else:                                                    # a school with no resident pupils: a work team
            team, _ = _teams(PL, np.array([i]), WB[work_block[i]]["jobs"]["C000"], WORK, rng); work[i] = work_slot[i] = team[0]
    missing = employed & ~wfh & (work < 0) & (staff_of < 0)
    work[missing] = work_slot[missing] = home[missing]          # no work place found (no job flows for the block)

    # ---- social groups: whole households, about 15 people, around a first household by distance rank
    size_hh = np.bincount(hh, minlength=n_hh)
    group = np.full(n_hh, -1, np.int64); free = np.flatnonzero(in_house)
    jitter = rng.random(n_hh) * 1e-6                             # households of one block: in random order
    g_id = 0
    for h0 in rng.permutation(free):
        if group[h0] >= 0: continue
        group[h0] = g_id; people = size_hh[h0]
        cand = np.flatnonzero(in_house & (group < 0))
        if len(cand):
            order = cand[np.argsort(miles(hlat[h0], hlon[h0], hlat[cand], hlon[cand]) + jitter[cand])]
            taken = np.zeros(len(order), bool)
            while people < SOCIAL_GROUP and not taken.all():
                left = np.flatnonzero(~taken)
                r = int(np.exp(rng.random() * np.log(len(left) + 1)))    # rank r with chance ~ 1/r
                k = left[min(max(r, 1), len(left)) - 1]
                taken[k] = True; group[order[k]] = g_id; people += size_hh[order[k]]
        g_id += 1
    n_groups = g_id
    gather = PL.new(GATHER, n_groups)                            # a group's gathering
    visit = np.full(n_hh, -1, np.int64); visit[in_house] = PL.new(GATHER, int(in_house.sum()))   # a household's visit
    members = [[] for _ in range(n_groups)]
    for h in np.flatnonzero(group >= 0): members[group[h]].append(h)
    width = max(len(x) for x in members)
    group_hh = np.full((n_groups, width), -1, np.int64)
    for g, x in enumerate(members): group_hh[g, :len(x)] = x

    # ---- congregations: the churchgoing households of a ZIP code area, about 70 people each
    congregation = np.full(n_hh, -1, np.int64)
    church_hh = np.zeros(n_hh, bool); church_hh[hh[np.asarray(pop["church"], bool)]] = True
    zcta = np.array([B[b]["zcta"] for b in hh_block])
    c_id = 0
    for z in np.unique(zcta[church_hh]):
        mem = rng.permutation(np.flatnonzero(church_hh & (zcta == z)))
        k = max(1, int(round(size_hh[mem].sum() / CONGREGATION)))
        for part in np.array_split(mem, k):
            congregation[part] = c_id; c_id += 1

    # ---- shared rides to work
    transit = np.full(n, -1, np.int64)
    jwrip = np.asarray(pop["jwrip"]).astype(int)
    car = employed & ~wfh & (commute == "drives a car or truck") & (jwrip >= 2) & (work_block != "")
    for w in np.unique(work_block[car]):
        for k in np.unique(jwrip[car & (work_block == w)]):
            mem = rng.permutation(np.flatnonzero(car & (work_block == w) & (jwrip == k)))
            for v in np.array_split(mem, max(1, int(np.ceil(len(mem) / k)))):
                pid = PL.new(CAR, virt=k - len(v), vkind=VIRT_WORKER)[0]; transit[v] = pid
    for mode, k in VEHICLE.items():
        mem = rng.permutation(np.flatnonzero(employed & ~wfh & (commute == mode)))
        for v in np.array_split(mem, max(1, int(np.ceil(len(mem) / k)))) if len(mem) else []:
            pid = PL.new(CAR)[0]; transit[v] = pid
    minutes = np.where(transit >= 0, np.asarray(pop["commute_min"], float) * 2.0, 0.0)

    return dict(home=home, work=work_slot, staff_of=staff_of, school=school, hh=hh, n_hh=n_hh, in_house=in_house,
                group=group, group_hh=group_hh, gather=gather, visit=visit, congregation=congregation,
                n_congregations=c_id, venues=venues, transit=transit, transit_min=minutes,
                place_type=np.array(PL.types, np.int8), virt=np.array(PL.virt, np.float64),
                vkind=np.array(PL.vkind, np.int8), n_places=len(PL.types))

