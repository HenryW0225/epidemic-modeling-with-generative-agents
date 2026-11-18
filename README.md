# Epidemic modeling with LLM-written daily schedules

Can an agent model whose residents' days are written by a large language model forecast what
happened after a real COVID-19 order? One agent per resident of Sanilac County, Michigan (40,611
people), with Huron County (31,407) as a replication. An LLM wrote each resident's days for fall 2020
and again after reading Michigan's November 18, 2020 order. Every model is fitted to the 9 weeks
before the order and forecasts the 5 weeks after it, against SEIR and XGBoost, with SEIR told the
order's published effect as a reference.

- The method, every choice and why: [METHODS.md](METHODS.md)
- Every result: [results/RESULTS.md](results/RESULTS.md), written by the run
- The report: [report/](report/) (`Epidemiological_Generative_AI_Agent_Based_Model.docx`)
- How the project got here, every version and its results: [PROJECT_HISTORY.md](PROJECT_HISTORY.md)

## Layout

```
run_all.sh                   runs every experiment for both counties (about 8 hours on the GPU box, a day on this laptop)
src/                         the code (below)
src/schedules/               how the schedules were made, on a GPU box (not needed to run the experiments)
data/                        Michigan-wide inputs: NYT cases, county populations, ACS PUMS for the 3-county area,
                             the 2020 time-use survey (atus2020/)
counties/<county>/
    county.json              name, population, 2020 presidential vote and 2020 Census profile
    data/                    the county's places (County Business Patterns, NCES) and the situation texts: fall 2020 and
                             Nov 18
    schedules/               the LLM-written schedules (never edited), the population they were written for, the
                             1,000-person gate (gate/, Sanilac) with the test without diary facts, and the GPU run's log
    results/                 everything the run writes for the county, with each step's log
results/                     both counties: RESULTS.md, the figures, table1.csv, run_all.log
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

Python 3.11 with NumPy, SciPy and Matplotlib. The results of record were run on the GPU box with the same
package versions as this laptop (`PATH=/venv/analysis/bin:$PATH XGB=/venv/xgb/bin/python ./run_all.sh`). XGBoost runs in `.venv-xgb`, a native (Apple silicon)
Python 3.9 with xgboost 2.1.4, because this Mac's main Python runs under Rosetta; its OpenMP library
is scikit-learn's copy, linked with `install_name_tool`. On another machine, `pip install xgboost`
and run_all.sh uses the usual python3.

## The code

| file | what it does |
|---|---|
| `county.py` | which county a run is for (the COUNTY variable) and where its files are |
| `data.py` | weekly infections from the data (cases / detection rate), the dates, the reporting delay |
| `locations.py` | puts every resident in specific places |
| `sim.py` | the agent simulation |
| `sir.py` | SEIR |
| `calibrate_risk.py` | each kind of place's risk, from its measured secondary attack rate |
| `run_experiment.py` | the main run: fits the agent model and SEIR, forecasts, the reference rows |
| `xgb.py` | XGBoost |
| `diagnose.py` | where and who gets infected, and how time in each place changed after the order |
| `check_start.py` | check: how many and who are infected at the start |
| `check_seir_params.py` | check: SEIR with all four of its numbers fitted |
| `check_place_split.py` | check: separate risks for homes and everywhere else |
| `check_sar.py` | check: each place's attack rate at the fitted multiplier |
| `check_fit_scale.py` | check: fitting on a log scale |
| `figures.py`, `summarize.py` | the two figures, table1.csv and RESULTS.md, from both counties' results |
| `schedules/` | `run_on_gpu.sh` checks every profile (`check_profiles.py`), then runs `generate.py` (the LLM), `gate.py` and `retry_bad.py`; `pums.py` and `profiles.py` turn census records into prompts; `compare_atus.py` compares schedules with the 2020 time-use diaries. The report reads `gate.py`'s and `compare_atus.py`'s measures, so each has one definition |
