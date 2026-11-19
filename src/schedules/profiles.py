"""Turn a resident into their profile for the prompt, and the places they may use.

The profile describes the person and nothing else: who they live with, where (their real town), their work and
school (the real places, from places.py), and what their own census record and the four survey-based habits say.
Everything is stated as a fact about the person; the prompt has no rules about what people should do.
"""
import numpy as np
from county import COUNTY, DATA
import pums, places

# place letters (generate.py PLACES explains them to the model)
H, W, R, S, C, M, F, V, G, P, E, N = "H", "W", "R", "S", "C", "M", "F", "V", "G", "P", "E", "N"

def alphabet(p, i, weekend=False):
    """Places this person can be in, from their own record: only the employed have work, only students school (and
    not at weekends), only churchgoers church; residents of an institution are inside it or seeing a doctor."""
    if p["lives"][i] == "institution":
        return [N, M]
    a = [H, C, M, F, V, G, E]
    if p["church"][i]: a.append(P)
    if p["employed"][i]:                                # where their work can happen: W workplace, R from home
        if p["commute"][i] == "works from home": a.append(R)
        elif p["essential"][i]: a.append(W)
        else: a += [W, R]
    if p["student"][i] and not weekend: a.append(S)     # US schools do not run at weekends
    return a

# ACS industry codes (INDP, 2018 Census industry classification) -> words
INDUSTRY = [(170, 290, "agriculture"), (370, 490, "mining"), (570, 690, "a utility"), (770, 770, "construction"),
            (1070, 3990, "manufacturing"), (4070, 4590, "wholesale trade"), (4670, 5790, "a store"),
            (6070, 6390, "transportation or warehousing"), (6470, 6780, "media or telecommunications"),
            (6870, 7190, "finance, insurance or real estate"), (7270, 7790, "a professional or business service"),
            (7860, 7890, "a school or college"), (7970, 8090, "a clinic or doctor's office"),
            (8170, 8170, "home health care"), (8180, 8180, "other health care services"), (8191, 8192, "a hospital"),
            (8270, 8290, "a nursing or residential care home"), (8370, 8470, "social services or childcare"),
            (8561, 8590, "arts, entertainment or recreation"), (8660, 8670, "a hotel or campground"),
            (8680, 8690, "a restaurant or bar"), (8770, 9090, "personal or repair services"),
            (9160, 9160, "a religious organization"), (9170, 9190, "a civic or professional organization"),
            (9290, 9290, "a private household"), (9370, 9590, "government"), (9670, 9870, "the armed forces")]
COW = {3: "for the local government", 4: "for the state government", 5: "for the federal government",
       6: "self-employed", 7: "self-employed, in their own company", 8: "without pay in a family business"}

def industry(code):
    for lo, hi, name in INDUSTRY:
        if lo <= code <= hi: return name
    return None

def school_text(g):
    """ACS grade code (SCHG) as words."""
    if g == 1: return "preschool"
    if g == 2: return "kindergarten"
    if 3 <= g <= 14: return f"grade {g - 2}"
    if g == 15: return "college"
    if g == 16: return "graduate school"
    return "school"

def clock(m):
    return f"{m // 60:02d}:{m % 60:02d}"

def member(p, j):
    """Another household member in a few words."""
    age = int(p["age"][j]); who = ("man" if p["sex"][j] == 1 else "woman") if age >= 18 else ("boy" if p["sex"][j] == 1 else "girl")
    if p["employed"][j] and p["job"][j]:
        role = f"works as {'an' if p['job'][j][0] in 'aeiou' else 'a'} {p['job'][j]}" + (
            " from home" if p["commute"][j] == "works from home" else "")
    elif p["student"][j]: role = f"in {school_text(int(p['grade'][j]))}"
    elif age >= 65: role = "retired"
    elif age < 5: role = "not yet at school"
    elif age < 16: role = "not at school"
    else: role = "not working"
    return f"a {who} aged {age} ({role})"

def text(p, i, members, P, world):
    """The profile of resident i. members: the other people in their household; world: places.assign() output."""
    age, sex = int(p["age"][i]), ("female" if p["sex"][i] == 2 else "male")
    home = world["home_block"][i]
    where = places.town_text(P, home)
    if p["lives"][i] == "institution":
        what = ("a nursing home" if world["facility"][i] == "nursing" else
                "an institution (a correctional facility or another residential institution)")
        return (f"Age {age}, {sex}. Lives in {what} {where}, {COUNTY} County, Michigan, and spends the day inside it "
                f"with the other residents and the staff.")
    out = [f"Age {age}, {sex}."]
    if p["lives"][i] == "dorm":
        out.append(f"Lives in a group home {where}, {COUNTY} County, Michigan.")
    elif not members:
        out.append(f"Lives alone {where}, {COUNTY} County, Michigan.")
    else:
        out.append(f"Lives {where}, {COUNTY} County, Michigan, with {len(members)} other "
                   f"{'person' if len(members) == 1 else 'people'}: " + "; ".join(member(p, j) for j in members) + ".")
    if p["lives"][i] == "home":
        if p["farm"][i]: out.append("The household lives on a farm.")
        if p["no_car"][i]: out.append("The household has no car.")
        if np.isfinite(p["hinc"][i]):
            inc = p["hinc"][i]
            out.append("Household income is under $5,000 a year." if inc < 5000 else
                       f"Household income is about ${int(round(inc / 5000.0)) * 5000:,} a year.")
    if p["employed"][i] and p["job"][i]:
        ind = industry(int(p["indp"][i])); cw = COW.get(int(p["cow"][i]))
        job = f"Works as {'an' if p['job'][i][0] in 'aeiou' else 'a'} {p['job'][i]}"
        if ind: job += f" in {ind}"
        if cw: job += f", {cw}"
        hrs = int(p["hours"][i])
        if hrs: job += f", {hrs} hours a week" + (" (part time)" if hrs < 30 else "")
        out.append(job + ".")
        # the work day from the ACS record: arrival at work (JWAP), rounded to the half hour, and the weekly hours spread
        # over 5 days (6 for those who work weekends), at most 12 hours (stated as clock times for everyone: given only a
        # start time, the second gate's part-timers were written full days)
        a_ = p["arrive"][i]
        per = hrs / (6.0 if p["weekend_work"][i] else 5.0)
        wmin = min(720, max(30, int(round(per * 60 / 30.0)) * 30)) if hrs else 0
        if a_ >= 0:
            start = int(round(a_ / 30.0)) * 30 % 1440; end = (start + wmin) % 1440
            if not wmin:
                out.append(f"Usually starts work at about {clock(start)}.")
            elif start + wmin > 1440:
                out.append(f"Usually works {'nights, ' if start >= 18 * 60 else ''}from about {clock(start)} to about "
                           f"{clock(end)} the next morning.")
            else:
                out.append(f"Usually works from about {clock(start)} to about {clock(end)}.")
        elif wmin:
            h_, m_ = divmod(wmin, 60)
            span = " ".join(x for x in ((f"{h_} hour{'s' if h_ != 1 else ''}" if h_ else ""), (f"{m_} minutes" if m_ else "")) if x)
            out.append(f"Usually works about {span} a day.")
        out.append("Usually works at weekends too." if p["weekend_work"][i] else "Does not normally work at weekends.")
        cm = p["commute"][i]
        if cm == "works from home":
            out.append("Works from home.")
        else:
            wb = world["work_block"][i]
            if wb and wb == world["home_block"][i] and world["self_employed"][i]:
                out.append("Works on the farm." if p["farm"][i] and industry(int(p["indp"][i])) == "agriculture"
                           else "Works at or near home.")
            elif wb:
                out.append("Works " + places.work_text(P, wb, P["fips"]) + ".")
            if cm:
                mn = int(p["commute_min"][i])
                if cm == "drives a car or truck":
                    k = int(p["jwrip"][i])
                    others = "1 other person" if k == 2 else ("9 or more other people" if k >= 10 else f"{k - 1} other people")
                    cm = f"rides to work in a car with {others}" if k >= 2 else (
                        "goes to work by car" if p["no_car"][i] else "drives to work alone")
                else:
                    cm = cm + " to work"
                out.append(cm[0].upper() + cm[1:] + (f", about {mn} minutes each way." if mn else "."))
            if p["essential"][i]:
                out.append("The job has to be done in person; it cannot be done from home.")
    elif not p["student"][i]:
        out.append("Is retired." if age >= 65 else ("Is a young child, not yet at school." if age < 5 else
                                                    "Is a child and does not go to school." if age < 16 else
                                                    "Does not currently work."))
    if p["student"][i]:
        g = int(p["grade"][i]); sc = world["school"][i]
        if g >= 15:
            kind = "college" if g == 15 else "graduate"
            out.append(f"Is a {kind} student; this autumn this person {pums.COLLEGE_MODE[p['college_mode'][i]]}."
                       if p["college_mode"][i] >= 0 else f"Is a {kind} student.")
        elif sc >= 0:
            s = P["schools"][sc]
            loc = "" if s["county"] == P["fips"] else " (outside the county)"
            out.append(f"Is in {school_text(g)} at {s['name']}{loc}.")
        elif sc == -2:
            out.append("Goes to a private preschool or daycare." if g == 1 else
                       f"Is in {school_text(g)} at a private school or is home-schooled (the census does not say which).")
        else:
            out.append(f"Is in {school_text(g)}.")
    out.append("Goes to church in person on Sundays." if p["church"][i] else "Does not go to church in person.")
    if p["lives"][i] in ("home", "dorm"):
        out.append(f"Outside {'work, school and church' if p['church'][i] else 'work and school'}, this autumn this "
                   f"person has {pums.CAUTION_ANSWER[p['caution'][i]]}.")
    if p["errands_difficulty"][i]:
        out.append("Has difficulty doing errands alone, such as visiting a doctor's office or shopping, because of a "
                   "physical, mental or emotional condition.")
    return " ".join(out)
