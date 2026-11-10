"""Turn a PUMS person record into the prompt text and the letters they may use."""
from county import COUNTY

# location alphabet, chosen per person from their own record
H, W, S, C, T, O, N = "H", "W", "S", "C", "T", "O", "N"
MEANING = {"H": "home", "W": "workplace", "S": "school", "C": "shop or errand",
           "T": "transit", "O": "other (visiting, worship, outdoors)",
           "N": "inside the care facility"}

def alphabet(p, i, weekend=False):
    """Letters this person can legitimately use. Impossible places are excluded
    structurally, so the model cannot put a retiree at work or a child in a job."""
    if p["lives"][i] == "institution":
        return [N, O]                                  # residents stay in the facility
    # T is NOT generated: commuting is added in the simulation from the person's
    # real ACS commute time (JWMNP), which is more accurate than asking the model.
    a = [H, C, O]
    if p["employed"][i]: a.append(W)
    if p["student"][i] and not weekend: a.append(S)    # US schools do not run weekends
    return a

def school_text(g):
    """ACS grade code (SCHG) as words."""
    if g == 1: return "is a student and attends preschool"
    if g == 2: return "is a student in kindergarten"
    if 3 <= g <= 14: return f"is a student in grade {g - 2}"
    if g == 15: return "is a college student"
    if g == 16: return "is a graduate student"
    return "is a student and attends school"

def text(p, i, household_ages):
    age, sex = int(p["age"][i]), ("female" if p["sex"][i] == 2 else "male")
    if p["lives"][i] == "institution":
        # institutional group quarters is nursing homes AND correctional/other facilities;
        # split by age rather than calling a child a nursing-home resident
        what = ("a nursing home or long-term care facility" if age >= 65 else
                "a residential group facility")
        return (f"Age {age}, {sex}, lives in {what} in {COUNTY} County, Michigan. "
                f"Spends the day inside the facility with the other residents and staff.")
    if p["lives"][i] == "dorm":
        base = f"Age {age}, {sex}, lives in a group home in {COUNTY} County, Michigan"
    else:
        others = [a for j, a in enumerate(household_ages) if j != 0]
        if not others:
            base = f"Age {age}, {sex}, lives alone in {COUNTY} County, Michigan"
        else:
            who = "1 other person" if len(others) == 1 else f"{len(others)} other people"
            base = (f"Age {age}, {sex}, lives in {COUNTY} County, Michigan with {who} "
                    f"(ages {', '.join(str(a) for a in others[:5])})")
    bits = []
    if p["employed"][i] and p["job"][i]:
        hrs = int(p["hours"][i])
        shift = (" part time" if 0 < hrs < 30 else "")
        art = "an" if p["job"][i][0] in "aeiou" else "a"
        bits.append(f"works as {art} {p['job'][i]}{shift}" + (f", {hrs} hours a week" if hrs else ""))
        # ACS gives arrival at work (JWAP). JWDP is departure FROM HOME on a different
        # coding, so we do not state an end time: we state the shift LENGTH instead,
        # which is what the schedule actually needs.
        a_ = p["arrive"][i]
        if hrs:
            per = hrs / (6.0 if p['weekend_work'][i] else 5.0)   # weekend workers spread hours over 6 days
            wmin = int(round(per * 60 / 30.0)) * 30
            if a_ >= 0:
                hmin = int(round(int(a_) / 30.0)) * 30 % 1440
                at = f"(they arrive at work about {int(a_)//60:02d}:{int(a_)%60:02d})"
                if hmin + wmin > 1440:
                    # the shift runs past midnight, so the day both starts and ends at work. Tested on 120
                    # night workers: shift in the right place for 90-98%, and on a sick day 28% still
                    # work (day workers 30%); wordings without the last sentence kept 87% at work when sick
                    first = hmin + wmin - 1440
                    bits.append(f"THIS PERSON WORKS NIGHTS. ON A WEEKDAY THEIR FIRST STRETCH IS W OF ABOUT {first} "
                                f"MINUTES, FOLLOWED BY ABOUT {hmin - first} MINUTES AWAY FROM WORK, AND THEIR LAST "
                                f"STRETCH IS W OF ABOUT {1440 - hmin} MINUTES, UNTIL MIDNIGHT {at}. "
                                f"If they do not go to work, they have neither W stretch")
                else:
                    bits.append(f"ON A WEEKDAY THIS PERSON MUST HAVE A W STRETCH OF ABOUT {wmin} "
                                f"MINUTES, starting after about {hmin} minutes at home {at}")
            else:
                bits.append(f"ON A WEEKDAY THIS PERSON MUST HAVE A W STRETCH OF ABOUT {wmin} MINUTES")
        cm = p["commute"][i]
        if cm == "works from home": bits.append("works from home, so their W stretch is time spent working at home")
        elif cm:
            mn = int(p["commute_min"][i])
            bits.append(f"{cm} to work" + (f", about {mn} minutes each way" if mn else ""))
        if p["essential"][i]:
            bits.append("this job has to be done in person; it cannot be done from home")
        bits.append("usually works on weekends as well as weekdays"
                    if p["weekend_work"][i] else "does not normally work at weekends")
        if p["student"][i]: bits.append(school_text(int(p["grade"][i])))   # working students still go to school
    elif p["student"][i]:
        bits.append(school_text(int(p["grade"][i])))
    elif age >= 65: bits.append("is retired and does not work")
    elif age < 16: bits.append("is a child and does not attend school or preschool")
    else: bits.append("does not currently work")
    bits.append("attends church in person on Sunday mornings" if p["church"][i]
                else "does not attend church in person")
    return base + ". " + ". ".join(b[0].upper() + b[1:] for b in bits) + "."
