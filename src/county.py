"""Which county a run is for, and where its files are.

The county comes from the COUNTY environment variable (sanilac or huron); run_all.sh sets it.
    data/                         Michigan-wide inputs, shared by both counties
    counties/<county>/county.json name, population and 2020 presidential vote
    counties/<county>/data/       the county's own inputs (places, the two situation texts)
    counties/<county>/schedules/  the LLM-written schedules, never edited
    counties/<county>/results/    everything the pipeline writes
"""
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = os.environ.get("COUNTY", "").lower()
if not (ROOT / "counties" / NAME / "county.json").is_file():
    raise SystemExit("set COUNTY to a folder in counties/ (sanilac or huron)")
DIR = ROOT / "counties" / NAME
SHARED, DATA, SCHEDULES, RESULTS = ROOT / "data", DIR / "data", DIR / "schedules", DIR / "results"
_settings = json.loads((DIR / "county.json").read_text())
COUNTY, POP = _settings["name"], int(_settings["population"])
VOTE = _settings.get("vote_2020")             # 2020 presidential vote (Michigan Manual), for caution (pums.py)
CENSUS = _settings["census_2020"]             # 2020 Census profile the population is weighted to (pums.py)

DRAW = int(os.environ.get("DRAW", "1"))       # which draw of the schedules (1: main; 2: the same prompts, other seeds)
_d = "" if DRAW == 1 else f"_d{DRAW}"
SCHED_BASE = SCHEDULES / f"sched_base{_d}.npy"     # fall 2020
SCHED_POL = SCHEDULES / f"sched_pol{_d}.npy"       # after reading the Nov 18 order
POP_FILE = SCHEDULES / "sched_base.pop.npz"   # the residents and places every set was written for
MAIN = RESULTS / f"run_experiment{_d}.npz"    # the fitted models and forecasts (run_experiment.py)
