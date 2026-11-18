"""Turn a PUMS person record into the prompt text and the letters they may use."""
from county import COUNTY
import pums

# location alphabet, chosen per person from their own record
H, W, S, C, T, O, N, R = "H", "W", "S", "C", "T", "O", "N", "R"

def alphabet(p, i, weekend=False):
    """Letters this person can legitimately use. Impossible places are excluded
    structurally, so the model cannot put a retiree at work or a child in a job."""
    if p["lives"][i] == "institution":
        return [N, O]                                  # residents: inside the facility, or out with others
    # T is NOT generated: commuting is added in the simulation from the person's
    # real ACS commute time (JWMNP), which is more accurate than asking the model.
    a = [H, C, O]
    if p["employed"][i]:                                # where their work can happen: W workplace, R from home
        if p["commute"][i] == "works from home": a.append(R)
        elif p["essential"][i]: a.append(W)
        else: a += [W, R]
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
        # ACS gives arrival at work (JWAP) and weekly hours; the work stretch is stated in clock times, the arrival
        # rounded to the half hour and the length the weekly hours spread over 5 days (6 for weekend workers).
        # JWDP is departure FROM HOME on a different coding, so it is not used.
        a_ = p["arrive"][i]
        home_job = p["commute"][i] == "works from home"
        L = "R" if home_job else ("W" if p["essential"][i] else "W OR R")   # the work letters this person may use
        days = "ON THE DAYS THEY WORK" if p["weekend_work"][i] else "ON MONDAY TO FRIDAY"
        clock = lambda m: f"{m // 60:02d}:{m % 60:02d}"
        if hrs:
            per = hrs / (6.0 if p['weekend_work'][i] else 5.0)   # weekend workers spread hours over 6 days
            wmin = max(30, int(round(per * 60 / 30.0)) * 30)
            if a_ >= 0:
                hmin = int(round(int(a_) / 30.0)) * 30 % 1440
                if hmin + wmin > 1440:
                    # the shift runs past midnight, so the day both starts and ends at work. Earlier wordings without
                    # the last sentence kept 87% of night workers at work when sick
                    first = hmin + wmin - 1440
                    bits.append(f"THIS PERSON WORKS NIGHTS. {days} THEIR DAY STARTS AT WORK ({L}) UNTIL ABOUT {clock(first)}, "
                                f"AND THEY ARE AT WORK AGAIN FROM ABOUT {clock(hmin)} UNTIL 24:00. "
                                f"If they do not work that day, they have neither work stretch")
                else:
                    bits.append(f"{days} THIS PERSON WORKS ({L}) FROM ABOUT {clock(hmin)} TO ABOUT {clock(hmin + wmin)}")
            else:
                bits.append(f"{days} THIS PERSON WORKS ({L}) ABOUT {wmin // 60} HOURS"
                            + (f" {wmin % 60} MINUTES" if wmin % 60 else "") + " A DAY")
        cm = p["commute"][i]
        if cm == "works from home": bits.append("works from home, so their work stretch is R")
        elif cm:
            mn = int(p["commute_min"][i])
            # the ACS "car, truck or van" commute includes riding with someone: in a household without a car, "goes"
            if cm == "drives a car or truck" and p["no_car"][i]: cm = "goes by car or truck"
            bits.append(f"{cm} to work" + (f", about {mn} minutes each way" if mn else ""))
        if p["essential"][i] and not home_job:
            bits.append("this job has to be done in person; it cannot be done from home")
        bits.append("usually works about 6 days a week, including at the weekend"
                    if p["weekend_work"][i] else "does not normally work at weekends")
        if p["student"][i]: bits.append(school_text(int(p["grade"][i])))   # working students still go to school
    elif p["student"][i]:
        bits.append(school_text(int(p["grade"][i])))
    elif age >= 65: bits.append("is retired and does not work")
    elif age < 16: bits.append("is a child and does not attend school or preschool")
    else: bits.append("does not currently work")
    if p["student"][i] and p["college_mode"][i] >= 0:                  # after the chain above, never inside it
        bits.append(f"this autumn this person {pums.COLLEGE_MODE[p['college_mode'][i]]}")
    bits.append("attends church in person on Sunday mornings" if p["church"][i]
                else "does not attend church in person")
    if p["lives"][i] in ("home", "dorm"):
        bits.append(f"outside work and school, this autumn this person has {pums.CAUTION_ANSWER[p['caution'][i]]}")
    if p["no_car"][i]: bits.append("the household has no car of its own")
    if p["errands_difficulty"][i]:
        bits.append("has difficulty doing errands alone, such as visiting a doctor's office or shopping, because of a "
                    "physical, mental or emotional condition")
    return base + ". " + ". ".join(b[0].upper() + b[1:] for b in bits) + "."
