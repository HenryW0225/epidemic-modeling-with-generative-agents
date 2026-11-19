"""Each resident's real home block, work block and school (counties/<county>/data/places.json, built by
src/prepare_places.py from 2020 Census, LODES and NCES data).

Drawn once per county with a fixed seed when the schedules are written, saved with the population, and used both by
the prompt (the person's town, where they work, their school) and by the simulation.
    home     each household takes one of the county's occupied homes (2020 Census, by block), farm households one
             outside the cities and villages; a few more households than homes share blocks at random. Residents of
             group quarters fill the county's facilities up to their 2020 Census size: people 65 and over in an
             institution the nursing facilities first, the other institutions next, the rest in proportion; group-home
             residents the non-institutional facilities
    work     the block of a job held by a resident of the same block group (LODES 2019, origin-destination): in the
             person's industry group, inside or outside the person's census area as their own ACS record says, and
             within reach of their own commute time (below). If no job fits, the industry and then the area are let go
             before the commute time. The self-employed are placed the same way (LODES does not count them; jobs of
             their industry near home stand in), except that farmers on a farm, and the self-employed whose commute is
             5 minutes or less, work where they live
    school   a regular school of the district they live in that teaches their grade (in proportion to enrolment);
             alternative and special-education schools only if the district has no regular one; if the district has
             none at all (the township K-8 districts), the nearest public school that has. Students the ACS records at
             a private school (or home school) take the seats of the county's private schools that teach their grade,
             nearest first, up to each school's enrolment (NCES PSS); the rest (school -2) are at a private school
             elsewhere or home-schooled, which the census does not tell apart
Commute time: the straight-line distance to work is at most the miles a car covers at 60 mph in the commute time (plus
1 mile) and at least those at 10 mph (minus 2 miles); on foot at most 4 mph, by bicycle 15 mph (plus half a mile).
"""
import json
import numpy as np
from county import DATA

SEED = 20201101
PUMA_COUNTIES = {"26063", "26151", "26157"}          # PUMA 26-01600: Huron, Sanilac, Tuscola
SELF_EMPLOYED = {6, 7, 8}                              # ACS COW: self-employed (not incorporated, incorporated), unpaid family work
SPEED = {"walks": (0.0, 4.0, 0.5), "rides a bicycle": (0.0, 15.0, 0.5)}   # mode: (lowest, highest mph, slack miles)
MOTOR = (10.0, 60.0)
INSTITUTION = ("gq_correctional", "gq_juvenile", "gq_other_inst")
GROUP_HOME = ("gq_other_noninst", "gq_college", "gq_military")

def load():
    return json.loads((DATA / "places.json").read_text())

def si_group(indp):
    """ACS industry code (INDP) -> LODES industry group: 0 goods producing, 1 trade, transportation and utilities,
    2 all other services."""
    if indp < 0: return 2
    if indp <= 490 or 770 <= indp <= 3990: return 0
    if 570 <= indp <= 690 or 4070 <= indp <= 6390: return 1
    return 2

def miles(lat1, lon1, lat2, lon2):
    """Great-circle distance in miles."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(np.minimum(a, 1.0)))

def reach(mode, minutes):
    """(nearest, farthest) straight-line miles to work for this mode and commute time; None when the time is unknown."""
    if not minutes or minutes <= 0: return None
    if mode in SPEED:
        lo, hi, slack = SPEED[mode]; return 0.0, hi * minutes / 60.0 + slack
    return max(0.0, MOTOR[0] * minutes / 60.0 - 2.0), MOTOR[1] * minutes / 60.0 + 1.0

def _fill(people, blocks, cap, rng):
    """Put people into blocks up to each block's capacity (largest first), the rest in proportion to capacity."""
    out = {}; left = list(rng.permutation(people)); room = {b: c for b, c in zip(blocks, cap)}
    if not len(left) or not blocks: return out
    for b in sorted(room, key=lambda x: -room[x]):
        take, left = left[:room[b]], left[room[b]:]
        for i in take: out[i] = b
        room[b] -= len(take)
    if left:
        w = np.array(cap, float); w = w / w.sum() if w.sum() > 0 else np.full(len(blocks), 1.0 / len(blocks))
        for i, k in zip(left, rng.choice(len(blocks), len(left), p=w)): out[i] = blocks[k]
    return out

def assign(pop, P=None, seed=SEED):
    """Arrays over residents: home_block, facility ('' at home; 'nursing', 'institution' or 'group home'), work_block
    ('' when none, the home block for those working where they live), self_employed, school (index into
    P['schools'], -1 when none, -2 private elsewhere or home school)."""
    P = P or load(); rng = np.random.default_rng(seed)
    n = len(pop["age"]); B = P["blocks"]; ids = sorted(B)
    lives = np.asarray(pop["lives"]); hid = np.asarray(pop["hid"]).astype(np.int64); age = np.asarray(pop["age"])
    farm = np.asarray(pop["farm"], bool)

    # ---- homes: each household its own occupied home; farm households outside the cities and villages
    home_block = np.full(n, "", object); facility = np.full(n, "", object)
    hh = np.unique(hid[lives == "home"])
    farm_hh = set(np.unique(hid[(lives == "home") & farm]).tolist())
    town = {b: B[b]["place"].endswith((" city", " village")) for b in ids}
    slots = np.concatenate([np.full(B[b]["occupied"], k) for k, b in enumerate(ids)])
    rural = rng.permutation(slots[[not town[ids[k]] for k in slots]]); urban = rng.permutation(slots[[town[ids[k]] for k in slots]])
    order_f = [h for h in rng.permutation(hh) if h in farm_hh]; order_o = [h for h in rng.permutation(hh) if h not in farm_hh]
    hmap = dict(zip(order_f, rural[:len(order_f)]))
    rest = np.concatenate([rural[len(order_f):], urban]); rest = rng.permutation(rest)
    hmap.update(zip(order_o, rest[:len(order_o)]))
    extra = [h for h in order_o[len(rest):]] + [h for h in order_f[len(rural):]]   # more households than homes
    hmap.update(zip(extra, slots[rng.integers(0, len(slots), len(extra))]))
    m = lives == "home"; home_block[m] = [ids[hmap[h]] for h in hid[m]]
    # ---- group quarters, up to each facility's 2020 Census size
    inst = np.flatnonzero(lives == "institution"); dorm = np.flatnonzero(lives == "dorm")
    nursing = [b for b in ids if B[b]["gq_nursing"] > 0]; other = [b for b in ids if sum(B[b][k] for k in INSTITUTION) > 0]
    old = inst[age[inst] >= 65]
    placed = _fill(old[:sum(B[b]["gq_nursing"] for b in nursing)], nursing, [B[b]["gq_nursing"] for b in nursing], rng)
    left = np.array([i for i in inst if i not in placed])
    cap_o = [sum(B[b][k] for k in INSTITUTION) for b in other]
    take = left[:sum(cap_o)]; placed.update(_fill(take, other, cap_o, rng))
    left = left[len(take):]
    if len(left):                                      # the rest: wherever institution places remain, then in proportion
        room = {b: B[b]["gq_nursing"] - sum(1 for v in placed.values() if v == b) for b in nursing}
        blocks = nursing + other; cap = [max(room[b], 0) for b in nursing] + [0] * len(other)
        if sum(cap) == 0: cap = [B[b]["gq_nursing"] for b in nursing] + cap_o
        placed.update(_fill(left, blocks, cap, rng))
    for i, b in placed.items():
        home_block[i] = b; facility[i] = "nursing" if B[b]["gq_nursing"] > 0 else "institution"
    homes_g = [b for b in ids if sum(B[b][k] for k in GROUP_HOME) > 0]
    for i, b in _fill(dorm, homes_g, [sum(B[b][k] for k in GROUP_HOME) for b in homes_g], rng).items():
        home_block[i] = b; facility[i] = "group home"
    assert (home_block != "").all()

    # ---- work
    cow = np.asarray(pop["cow"]); indp = np.asarray(pop["indp"]); powpuma = np.asarray(pop["powpuma"])
    commute = np.asarray([c or "" for c in pop["commute"]]); minutes = np.asarray(pop["commute_min"], float)
    employed = np.asarray(pop["employed"], bool); wfh = commute == "works from home"
    self_emp = employed & np.isin(cow, list(SELF_EMPLOYED))
    at_home = self_emp & ~wfh & ((farm & (indp >= 170) & (indp <= 290)) | (minutes <= 5))
    work_block = np.full(n, "", object); work_block[at_home] = home_block[at_home]
    WB = P["work_blocks"]
    wl = {w: (v["lat"], v["lon"]) for w, v in WB.items()}
    for i in np.flatnonzero(employed & ~wfh & ~at_home):
        b = B[home_block[i]]; flows = P["jobs"].get(home_block[i][:12]) or {}
        if not flows: continue
        ws = list(flows); counts = np.array([flows[w] for w in ws], float)            # (k, 3) by industry group
        lat = np.array([wl[w][0] for w in ws]); lon = np.array([wl[w][1] for w in ws])
        d = miles(b["lat"], b["lon"], lat, lon)
        g = si_group(int(indp[i])); r = reach(commute[i], minutes[i])
        band = np.ones(len(ws), bool) if r is None else (d >= r[0]) & (d <= r[1])
        area = np.ones(len(ws), bool)
        if powpuma[i] and powpuma[i] != "outside Michigan":
            inside = powpuma[i] == "01600"
            area = np.array([(w[:5] in PUMA_COUNTIES) == inside for w in ws])
        for ok, c in ((band & area, counts[:, g]), (band & area, counts.sum(1)), (band, counts.sum(1)),
                      (area, counts[:, g]), (np.ones(len(ws), bool), counts.sum(1))):
            wgt = np.where(ok, c, 0.0)
            if wgt.sum() > 0: break
        work_block[i] = ws[rng.choice(len(ws), p=wgt / wgt.sum())]

    # ---- schools (ACS SCHG: 1 preschool, 2 kindergarten, 3-14 grades 1-12, 15-16 college)
    S = P["schools"]; school = np.full(n, -1)
    grade = np.asarray(pop["grade"]).astype(int) - 2
    student = np.asarray(pop["student"], bool) & (lives != "institution")
    private = np.asarray(pop["sch_type"]) == 3
    lat = np.array([s["lat"] for s in S]); lon = np.array([s["lon"] for s in S])
    seats = np.array([0 if s["public"] else s["enrollment"] for s in S])
    for i in rng.permutation(np.flatnonzero(student & (grade <= 12))):
        g = grade[i] if grade[i] >= -1 else int(np.clip(age[i] - 5, -1, 12))
        b = B[home_block[i]]
        serves = [j for j, s in enumerate(S) if s["lo"] <= g <= s["hi"]]
        if private[i]:                                               # the nearest private school with a seat left
            pool = [j for j in serves if not S[j]["public"] and seats[j] > 0]
            if pool:
                d = miles(b["lat"], b["lon"], lat[pool], lon[pool]); j = pool[int(np.argmin(d))]
                school[i] = j; seats[j] -= 1
            else:
                school[i] = -2
            continue
        mine = [j for j in serves if S[j]["public"] and S[j]["district"] == b["district"]]
        pool = [j for j in mine if S[j]["type"] == 1] or mine
        if pool:
            w = np.array([S[j]["enrollment"] for j in pool], float); school[i] = pool[rng.choice(len(pool), p=w / w.sum())]
            continue
        pub = [j for j in serves if S[j]["public"] and S[j]["type"] == 1] or [j for j in serves if S[j]["public"]]
        if pub:
            d = miles(b["lat"], b["lon"], lat[pub], lon[pub]); school[i] = pub[int(np.argmin(d))]
    return dict(home_block=home_block.astype(str), facility=facility.astype(str), work_block=work_block.astype(str),
                self_employed=self_emp, school=school)

def _name(place):
    """'Sandusky city' -> 'Sandusky'; 'Snover CDP' -> 'Snover'."""
    for suffix in (" city", " village", " CDP"):
        if place.endswith(suffix): return place[:-len(suffix)]
    return place

def town_text(P, block):
    """Where a block is, in words: its city or village, or the township and the nearest town."""
    b = P["blocks"][block]
    if b["place"].endswith((" city", " village")):
        kind = b["place"].rsplit(" ", 1)[1]
        return f"in the {kind} of {_name(b['place'])}"
    towns = _towns(P)
    d = {t: miles(b["lat"], b["lon"], la, lo) for t, (la, lo) in towns.items()}
    t = min(d, key=d.get); k = max(1, round(d[t]))
    return f"in the countryside of {b['township']}, about {k} mile{'s' if k != 1 else ''} from {t}"

_TOWNS = {}
def _towns(P):
    """The county's cities and villages and their population-weighted centres."""
    key = id(P)
    if key not in _TOWNS:
        acc = {}
        for b in P["blocks"].values():
            if b["pop"] > 0 and b["place"].endswith((" city", " village")):
                a = acc.setdefault(_name(b["place"]), [0.0, 0.0, 0.0])
                a[0] += b["pop"]; a[1] += b["pop"] * b["lat"]; a[2] += b["pop"] * b["lon"]
        _TOWNS[key] = {k: (v[1] / v[0], v[2] / v[0]) for k, v in acc.items()}
    return _TOWNS[key]

def work_text(P, block, home_county):
    w = P["work_blocks"][block]
    where = _name(w["place"]) if w["place"] else w["township"]
    return f"in {where}" if w["county"] == home_county else f"outside the county, in {where} ({w['county_name']})"
