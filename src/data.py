"""The county's COVID-19 data for autumn 2020.

Reported cases are used exactly as published (NYT county data). We never alter them. To
express model infections in reported-case units we use a detection rate measured from CDC's
Michigan serosurvey against Michigan's own reported cases, interpolated per date. Antibodies
take about two weeks after infection to show up, and cases are reported about 10 days after
infection (REPORT_LAG), so a survey taken on day t is compared with the cases reported by day
t - 4: both count the people infected before about day t - 14. Nothing in this file is fitted.
The rates use every survey round, including those published after the forecast starts: the same
for every model (the data as finally published, not as known at the time).
"""
import csv, datetime as dt, os
import numpy as np
from county import COUNTY, POP, SHARED     # the county's name and 2020 Census population (county.py)

STATE = "Michigan"
STATE_POP = 10_077_331             # Michigan, 2020 Census
START = dt.date(2020, 9, 16)       # weeks run Wednesday to Tuesday, aligned with the order
END   = dt.date(2020, 12, 22)      # ends before the Dec 21 easing and Christmas can show up in cases
MANDATE = dt.date(2020, 11, 18)    # Michigan's "pause" order (MDHHS, Nov 15), the single change
FIT_END = MANDATE - dt.timedelta(days=14)   # the forecast starts two weeks before the order: every model is fitted
                                   # on the 7 weeks Sep 16 - Nov 3 and forecasts the 7 weeks Nov 4 - Dec 22, so the
                                   # first weeks of the forecast test the fall schedules alone (with the 10-day reporting
                                   # delay, the order shows in reported cases from about Nov 28)
# a check with another fitting window (FIT_END=2020-11-18: version 1's test, fitted on the 9 weeks up to the order and
# forecasting the 5 after it); its results are saved with a tag of their own, so the main results are never overwritten
FIT_TAG = ""
if os.environ.get("FIT_END"):
    FIT_END = dt.date.fromisoformat(os.environ["FIT_END"]); FIT_TAG = f"_fit{FIT_END:%m%d}"
# Days from infection to a reported case: about 5 to symptoms (Lauer et al. 2020, median 5.1; the
# model's own latent + presymptomatic stages), a median 3-4 from symptoms to a test (CDC MMWR 2020:
# 4 days from onset to specimen collection for health care personnel; outpatients felt unwell for
# 3 days before testing) and 1-2 for the result and the report (lab turnaround about 2 days in
# November 2020). Used by every model.
REPORT_LAG = 10
SERO_LAG = 14 - REPORT_LAG         # days: survey on day t vs cases reported by t - 4 (see above)

# CDC Nationwide Commercial Laboratory Seroprevalence Survey, Michigan:
# specimen collection midpoint -> % with antibodies (all ages)
SERO = [(dt.date(2020, 8, 5), 3.4), (dt.date(2020, 8, 18), 4.2), (dt.date(2020, 8, 30), 3.4),
        (dt.date(2020, 9, 15), 3.7), (dt.date(2020, 9, 27), 3.4), (dt.date(2020, 10, 11), 3.2),
        (dt.date(2020, 11, 4), 8.6), (dt.date(2020, 11, 17), 8.8), (dt.date(2020, 12, 1), 10.3),
        (dt.date(2020, 12, 20), 15.1), (dt.date(2021, 1, 4), 17.5)]

def _cum(county=None):
    out = {}
    for r in csv.DictReader(open(SHARED / "nyt2020_mi.csv")):
        if r["state"] != STATE or not r["cases"]: continue
        if county and r["county"] != county: continue
        d = dt.date.fromisoformat(r["date"])
        out[d] = out.get(d, 0) + int(r["cases"])
    return out

def weekly(county=COUNTY):
    cum = _cum(county)
    dates, vals = [], []
    d = START
    while d + dt.timedelta(6) <= END:
        a = max([x for x in cum if x < d], default=None)
        b = max([x for x in cum if x <= d + dt.timedelta(6)], default=None)
        if a and b:
            dates.append(d); vals.append(max(cum[b] - cum[a], 0))
        d += dt.timedelta(7)
    return np.array(dates), np.array(vals, float)

def detection_rate(dates):
    """Share of infections that were reported, measured per date from serology."""
    st = _cum(None)
    xs, ys = [], []
    for mid, pct in SERO:
        c = max([d for d in st if d <= mid - dt.timedelta(SERO_LAG)], default=None)
        if c is None or mid > max(st): continue
        xs.append(mid.toordinal()); ys.append((100.0 * st[c] / STATE_POP) / pct)
    return np.interp([d.toordinal() for d in dates], np.array(xs, float), np.array(ys, float))

def load():
    dates, cases = weekly()
    det = detection_rate(dates)
    fit_weeks = int(sum(1 for d in dates if d < FIT_END))     # weeks used for fitting
    return dict(dates=dates, reported=cases, detection=det,
                infections_est=cases / det, pop=POP,
                fit_weeks=fit_weeks,
                mandate_week=next(i for i, d in enumerate(dates) if d + dt.timedelta(7) > MANDATE))
