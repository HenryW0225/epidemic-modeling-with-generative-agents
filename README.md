# Epidemic modeling with LLM-written daily schedules

Can an agent model whose residents' days are written by a large language model forecast what
happened after a real COVID-19 order? One agent per resident of Sanilac County, Michigan (40,611
people), with Huron County (31,407) as a replication, each resident in real places (2020 Census blocks, LODES
jobs, NCES schools). An LLM wrote each resident's days for fall 2020 and again after reading Michigan's November 18,
2020 order. Every model is fitted to the 7 weeks reported Sep 16 - Nov 3 and forecasts the 7 weeks Nov 4 - Dec 22
(the order took effect two weeks in), against SEIR and XGBoost, with SEIR told the order's published effect as a
reference.

- The method, every choice and why: [METHODS.md](METHODS.md)
- Every result: [results/RESULTS.md](results/RESULTS.md), written by the run
- The report: [report/](report/) (`Epidemiological_Generative_AI_Agent_Based_Model.docx`)
- How the project got here, every version and its results: [PROJECT_HISTORY.md](PROJECT_HISTORY.md)

## Layout

```
run_all.sh                   runs every experiment for both counties (several hours on a box with 40+ CPU cores)
src/                         the code (below)
src/schedules/               how the schedules were made, on a GPU box (not needed to run the experiments)
data/                        Michigan-wide inputs: NYT cases, county populations, ACS PUMS for the 3-county area,
                             the 2020 time-use survey (atus2020/)
counties/<county>/
    county.json              name, population, 2020 presidential vote and 2020 Census profile
    data/                    places.json (the county's blocks, homes, group quarters, job flows and job locations, schools;
                             built by src/prepare_places.py from 2020 Census, LODES 2019 and NCES files, sources and md5
                             inside), the situation texts (fall 2020, Nov 18); data/diary_facts_fall2020.txt is shared
    schedules/               the LLM-written schedules, two draws (never edited), the population and places they were
                             written for, the 1,000-person gate (gate/, Sanilac), and the GPU run's log
    results/                 everything the run writes for the county, with each step's log
results/                     both counties: RESULTS.md, the figures, table1.csv, the runs' logs
report/                      the Word report: facts.py reads the results, build_report.js writes the .docx
```

`data/`, `counties/*/data` and `counties/*/schedules` are inputs; nothing the run does writes there.

## Run

```
./run_all.sh
```

It runs each step below for both counties (the main run takes under an hour; the checks take the rest),
stops at the first failure, and records in `results/run_all.log` when it ran, the code's checksums and the
inputs' checksums. One step for one county: `COUNTY=sanilac python3 src/run_experiment.py`. One county at a
time, with the same results: `COUNTIES=sanilac FIGURES=0 ./run_all.sh`, then `COUNTIES=huron ./run_all.sh`.

Python 3.11 with NumPy, SciPy and Matplotlib. Version 2's results were run on the two GPU boxes that wrote the
schedules, one county each (Sanilac on the Texas box, Huron on the Los Angeles box), with the same package versions as
this laptop: `COUNTIES=<county> FIGURES=0 D2=0 ./run_all.sh` once the first draw was written, then
`COUNTIES=<county> FIGURES=0 STEPS=d2 ./run_all.sh` for the second (both with
`PATH=/venv/analysis/bin:$PATH XGB=/venv/xgb/bin/python`). The two boxes' logs are joined in `results/run_all.log`, and
`figures.py` and `summarize.py` then ran on the Texas box. Version 3 (the results of record since November 25) ran
on one 40-CPU box with Python 3.12.3, NumPy 2.4.6 and SciPy 1.17.1: the main run and the old test on November 24
(`results/box_log_2026-11-24.txt`), every other step on November 25, one at a time as run_all.sh runs them
(`results/box_log_v3_2026-11-25.txt`; the box has no Matplotlib, so `diagnose.png` was drawn on the laptop from
`diagnose.npz`). Version 2's runs (`run_experiment_nooutside*.npz`) and XGBoost's come from `results/run_all.log`.
A run gives the same numbers on the same kind of processor;
on another, rounding in the last digits can change individual runs (XGBoost's forecasts differ between the two boxes in
the 8th digit). XGBoost runs in `.venv-xgb`, a native (Apple silicon) Python 3.9 with xgboost 2.1.4, numpy 2.0.2 and
scikit-learn 1.6.1 (the same on the boxes), because this Mac's main Python runs under Rosetta; its OpenMP library is
scikit-learn's copy, linked with `install_name_tool`. On another machine, `pip install xgboost scikit-learn` and
run_all.sh uses the usual python3.

## The code

| file | what it does |
|---|---|
| `county.py` | which county a run is for (the COUNTY variable) and where its files are |
| `data.py` | weekly infections from the data (cases / detection rate), the dates, the reporting delay |
| `prepare_places.py` | builds each county's places.json from the government files (run once) |
| `locations.py` | every resident's places in one run: teams, classrooms, venues, social groups, congregations, carpools |
| `sim.py` | the agent simulation |
| `sir.py` | SEIR |
| `calibrate_risk.py` | each kind of place's risk, from its measured secondary attack rate |
| `run_experiment.py` | the main run: fits the agent model and SEIR, forecasts, the reference rows; also the stability runs (`SEED0`, `DRAW`) and three checks: version 1's test (`FIT_END=2020-11-18`), the season (`SEASON=1`) and version 2's unsimulated people (`OUTSIDE=0`) |
| `outside.py` | the infections from outside the county: the people we do not simulate as infectious as Michigan's people at the time (since version 3) |
| `season.py` | the check with transmission that follows the season (Gavenčiak et al. 2022); off in the main run |
| `xgb.py` | XGBoost |
| `diagnose.py` | where and who gets infected, and how time in each place changed after the order |
| `check_start.py` | check: how many and who are infected at the start |
| `check_seir_params.py` | check: SEIR with all four of its numbers fitted |
| `check_place_split.py` | check: separate risks for homes and everywhere else |
| `check_sar.py` | check: each place's attack rate at the fitted multiplier |
| `check_fit_scale.py` | check: fitting on a log scale |
| `figures.py`, `summarize.py` | the three figures (the model, the forecasts, the order), table1.csv and RESULTS.md, from both counties' results |
| `schedules/` | `run_on_gpu.sh` checks every profile (`check_profiles.py`), runs `generate.py` (the LLM; sets split over GPUs and joined by `merge_shards.py`) and `gate.py`; `pums.py`, `places.py` and `profiles.py` turn census records and real places into prompts; `compare_atus.py` compares schedules with the 2020 time-use diaries and computes the prompt's diary facts. The report reads `gate.py`'s and `compare_atus.py`'s measures, so each has one definition |
