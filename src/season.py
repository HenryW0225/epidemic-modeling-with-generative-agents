"""A check, off in the main run: transmission that follows the season (SEASON=1), for the agent model and SEIR alike.

Gavenčiak et al. 2022 (PLoS Comput Biol 18(8): e1010435; 143 European regions, 2020-21) model it as a cosine over the
year peaking on January 1, with R at the summer trough / R at the winter peak = (1 - gamma) / (1 + gamma): a median 42.1%
lower on July 1 than on January 1 (95% range 24.7%-53.4%), so gamma = 0.267. Taken from the paper, not fitted: each
model's own fitted number sets the level, this factor only how transmission changes over the weeks (about a quarter
higher in mid-November than in mid-September).

Tried on 2026-11-20 after Wael's review of version 2, as the main run; dropped on 2026-11-21: it fits the 7 weeks better
and improves the 7-week forecast in Huron, but on version 1's test (FIT_END=2020-11-18) every model with it overshoots
December far more (PROJECT_HISTORY.md section 9). Its runs are saved with "_season" in their names.
"""
import datetime as dt, math, os

PUBLISHED = 0.267                    # Gavenčiak et al. 2022, median
GAMMA = PUBLISHED if os.environ.get("SEASON") == "1" else 0.0
TAG = "_season" if GAMMA else ""     # in the names of the result files made with it
PEAK_DAY = (1, 1)                    # January 1, as in the paper

def factor(day0, t=0.0):
    """Transmission t days after the date day0, relative to its average over the year (1 exactly without the season)."""
    d = (day0 - dt.date(day0.year, *PEAK_DAY)).days + t
    return 1.0 + GAMMA * math.cos(2 * math.pi * d / 365.25)
