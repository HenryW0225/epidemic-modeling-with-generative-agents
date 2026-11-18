# Project history

The whole project from its start: each stage, what it found, why the next one changed something, and the
results of every run, including the superseded ones. METHODS.md describes the method as it is now; this file
keeps the path. Numbers come from the run logs and the notes kept at the time. Superseded material is in
`~/Documents/Wael/epidemic-archive-2026-11-08/` (its README lists what is where).

## Timeline

| dates (2026) | stage | outcome |
|---|---|---|
| September | proposal and prototype | 100 LLM agents; Henry joins |
| October 5-8 | city experiments (New York, then four cities) | agent models beat SIR on New York deaths; Henry first author |
| October 23-25 | Cerro Gordo County, Iowa | one agent per resident; cases turned before the order, so a new county |
| October 25 - November 11 | Sanilac and Huron, first version | first county results; the professors' questions; one code base |
| November 11-15 | schedules rebuilt | whole weeks, diary-calibrated, census-weighted counties |
| November 15-17 | final schedules and their first analysis | reviewed; one fairness fix; mixed result |
| November 17-18 | cleanup and the clean rerun | one main track; the results of record |

## 1. The start (September 2026)

- Offered by Wael El Khateeb and Chanaka Kottegoda: NSF proposal "Infectious Disease Transmission Modeling with
  Generative AI Agents". Henry's first role: the SIR baseline.
- Prototype: 100 agents, each with a profile; an LLM writes each day as 48 half-hour slots; contacts come from
  sharing a place; influenza-like parameters.

## 2. City experiments (October 5-8)

- October 5: New York, spring 2020, weekly deaths. LLM time splits (home, work, community) for 54 cached
  archetypes, in a mean-field SEIRD: RMSE 913 against SIR's 1,362; the age pattern of deaths reproduced.
- October 6: four cities (New York, Chicago, Phoenix, Detroit) with the same LLM library: RMSE agent / SIR
  928/1,362, 146/108, 52/83, 122/122. A bug that scaled the population twice was found because the four curves
  had identical shapes.
- October 6: New York's real policy dates, with the LLM reading each policy and changing behaviour: RMSE 1,195
  against SIR's 1,362, with behaviour taken only from the LLM's reading.
- October 7: real places (homes, workplaces, schools, shops, subway cars) and LLM timetables for 150,000
  agents: RMSE 1,035 against 1,362. Three bugs fixed before the results (a missing "sick" day filled as all
  home; a household attack rate of 90%, then pinned to 17%; children in one-person households).
- October 7: every run asking the LLM again (8 runs): RMSE 967. Asking again about doubled the spread of
  outcomes, so cached schedules understate the uncertainty (kept for later).
- October 8: Henry first author; the first paper to be submitted before the end of 2026.
- Archive: `earlier-experiments/` (city-nyc, omaha, the school model).

## 3. Cerro Gordo County, Iowa (October 23-25)

- One agent per resident (42,450), each with LLM-written days (Qwen2.5-32B-AWQ, 4 day types by 4 health
  states), fitted to the 9 weeks before Iowa's November 17 order: forecast error SEIR 1,755, agent model
  without the order 1,366, with it 1,170.
- October 24: each place's risk set from its measured secondary attack rate (Thompson et al. 2021; Hershow et
  al. 2021 for schools) instead of asserted weights; presymptomatic stage, age-specific susceptibility (Davies et
  al. 2020), church and shared rides added.
- October 25: a realism audit found the fall schedules had no pandemic context, and the county's cases had
  turned before its order could show in them, so the county could not test the order. A screen of US counties
  (25,000-125,000 people, one statewide order, cases rising into the week after it, a peak 1-3 weeks later and
  a fall of at least a quarter) found 78 counties, 14 in Michigan; Sanilac had the cleanest shape.
- Archive: `earlier-experiments/cerro-gordo/`.

## 4. Sanilac and Huron, first version (October 25 - November 11)

- October 25-26: Sanilac's schedules, written with a factual fall 2020 situation, then Huron's as a replication
  (the same census area). First results, 5 forecast weeks: Sanilac SEIR 1,064, agent 520, agent with the order
  379; Huron 1,290, 536, 294.
- October 26-27: reference forecasts added (SEIR told the order's published 18% effect; a flat line); the
  reporting delay set to 10 days from published delays (was 7). A variant with a week's gap before the order
  was tried and dropped.
- November 7, the professors' questions: fit SEIR directly and explain its numbers; who is infected at the
  start; can the data set each place's risk; try XGBoost.
- November 8: SEIR solved as differential equations and fitted directly; XGBoost added; the checks added. Fitting
  two numbers per model was not pinned down by 9 weeks (fits drifted to 3 starting infections with fast growth),
  so the number infected at the start is taken from the data for both models and each model fits one number.
  One code base and `run_all.sh`, checksums of every input recorded.
- November 9: the clean run of this version (table A). November 9-11: the first Word report, built from the
  results with checks on every sentence; the COVID-19 Forecast Hub ensemble added as a real-time forecast; SEIR
  given the agent model's own infectious period (6.6 days).
- Archive: `per-county-originals/`, `results-v1-2026-11-09/`, `schedules-v1-2026-10-26/`.

## 5. The schedules rebuilt (November 11-15)

- November 11: compared with the fall 2020 American Time Use Survey (ATUS) diaries of rural areas, the
  schedules had about an eighth of the real weekday time with others away from home (0.10 against 0.81 hours)
  and too many errands. The cause was the prompt (one typical day per day type), not the model.
- Redesign, each version tested on the same 1,000 Sanilac residents against pass marks written before the test:
  a whole week per person (14 days), clock times, working from home; Qwen3.8-27B-FP8 (it followed work hours far
  better than Qwen2.5-32B); a paragraph of facts from the fall 2020 diaries (only from before November 18). A
  population average in the prompt was applied to everyone alike, so the spread between people comes from each
  household's caution that autumn (Gallup Panel, mixed by the county's 2020 vote), with difficulty doing
  errands and having no car from the ACS. Church set from the diaries (12% of Sundays) instead of self-reported
  attendance (21%). Without the facts the LLM gave 0.39 hours a day with others on weekdays against the
  diaries' 0.97, so the facts calibrate the level (the November 11 test, kept in `counties/sanilac/schedules/gate/`).
- November 12, the gate (1,000 Sanilac people): every check passed; the order cut time with others by about a
  third. Two tests of local case news (table C) found no effect beyond the order, so only the fall and
  November 18 sets were made.
- November 12: a bug that would have written every set as Huron was found before any set; the generator now
  refuses a county mismatch.
- November 13-14: first full sets and their analysis (table B), superseded by the sweep below.
- November 14, a sweep for inconsistencies before the final run: shops counted everyone present as a close
  contact and carried 38% of infections (now pairs in shops and at church, shops chosen by their size); each
  county's people weighted to its own 2020 Census profile (Huron had 21.6% aged 65+ against 26.2%); the
  institutions' younger residents moved out of the care homes; weekend work from the diaries; college class mode
  from IPEDS. All four sets regenerated.
- November 15: an edit had left most profiles contradicting themselves (workers also "does not currently work");
  found before any analysis and fixed. `check_profiles.py` now checks every profile against its record before
  any generation. All four sets regenerated: the final sets.
- Archive: `schedule-prompt-tests-2026-11/` (every test, its prompt and scores, the superseded runs).

## 6. The final schedules and their first analysis (November 15-17)

- While the sets were written, a review of every changed line with an independent second reader found and fixed:
  the institutions' younger residents calibrated as a household (household rate 8% high); an index case at a shop
  or church grouped differently in the calibration than in the simulation (shop rate 8% high); unwell students
  at school on a day without school; Labor Day as a normal day. `gate.py` rebuilt the population from current
  code instead of the saved one; fixed, it reproduces the November 12 gate exactly.
- November 16: Henry asked whether the diary facts in the prompt amount to fitting. The run was stopped to
  rebuild the prompt from the 2019 diaries, then resumed from its checkpoints with identical code: the facts
  calibrate the baseline level from measured behaviour before the order and never touch the forecast weeks,
  while a 2019 version would leave the baseline to the LLM's guess of how people changed in 2020. The diary
  comparison is reported as a calibration check, not validation.
- November 16: an independent review of the whole method and code found no forecast-week data in any fit and
  confirmed the dates, the November 18 switch, the schedule-day order and the transmission arithmetic. One real
  problem: XGBoost's and the Forecast Hub's case forecasts were converted to infections with each forecast week's
  detection rate, which comes from serosurveys taken after November 17. Fixed to the last fitted week's rate,
  which lowered their errors (XGBoost 234 to 158 in Sanilac, 316 to 258 in Huron).
- November 16-17: the first analysis of the final sets (table D). The agent model with the order was third of six
  in both counties; its infections level off as soon as the order can reach them, while real infections stayed
  high two to three more weeks.

## 7. Cleanup and the clean rerun (November 17-18)

- Henry: one main track, nothing that draws questions, a lean code base. Kept: the agent model with and without
  the order, SEIR, XGBoost, and SEIR told the order (the standard way to add a policy to SEIR, and the forecast
  that beat ours in table D, so it stays). Moved to the archive (`removed-2026-11-17/`, same paths): the
  Forecast Hub ensemble (code, its two data files, results), the flat line, the local-news tests (code, six
  situation texts, six test sets) and the gate review tool, three extra figures, the generation progress logs,
  and an unused table in `profiles.py`.
- One fix decided before the rerun, from the same review: the agent model's one number was found on a grid with
  9% steps while SEIR's is solved exactly. A last grid of 3% steps now follows (the multiplier known to about
  1.5%), in every fit, main run and checks alike.
- The clean rerun, from the cleaned code and the same schedules, one invocation of `run_all.sh`: table E, the
  results of record.

## Results of each run

### A. November 9: the first version's schedules (archived)

Forecast error, infections per week (RMSE):

| model | Sanilac, 9 fitted weeks | Sanilac, 5 forecast | Huron, 9 fitted | Huron, 5 forecast |
|---|---|---|---|---|
| SEIR | 70 | 371 | 69 | 224 |
| XGBoost | - | 234 | - | 316 |
| agent model, no change | 65 | 544 | 69 | 311 |
| agent model, Nov 18 schedules | 65 | 408 | 69 | 177 |
| SEIR told the order (18% cut) | 70 | 197 | 69 | 198 |
| flat line | 267 | 276 | 287 | 247 |

First 3 forecast weeks: agent with the order 66 / 64, SEIR 119 / 106, Forecast Hub ensemble 410 / 265. The
order's effect: -12.6% (Sanilac), -17.4% (Huron). Where infections happened, Sanilac: gatherings 32%, homes
30%, shops 30%.

### B. November 13-14: rebuilt schedules, before the November 14 sweep (superseded)

| model | Sanilac, 9 fitted weeks | Sanilac, 5 forecast | Huron, 9 fitted | Huron, 5 forecast |
|---|---|---|---|---|
| SEIR | 68 | 406 | 66 | 248 |
| agent model, no change | 73 | 283 | 70 | 295 |
| agent model, Nov 18 schedules | 73 | 246 | 70 | 148 |
| SEIR told the order (18% cut) | 68 | 203 | 66 | 182 |
| flat line | 267 | 276 | 287 | 247 |

The order's effect: -23.9% and -24.2%. Superseded: shops carried 38% (Sanilac) and 29% (Huron) of infections
from counting every shopper present as a contact, and the populations were not yet weighted to each county.

### C. The local-news tests (Sanilac gate, 1,000 people; archived)

Hours a day with others, adults 18+, healthy week, the same people in every set:

| situation | hours | against the order alone |
|---|---|---|
| fall 2020 | 0.903 | +48% |
| November 18 order | 0.609 | 0 |
| test 1, case counts: 1 in 400 / 200 / 100 residents | 0.549 / 0.621 / 0.595 | -9.9% / +2.0% / -2.3% |
| test 2, deaths and "most residents know someone": 1 in 400 / 200 / 100 | 0.577 / 0.531 / 0.558 | -5.2% / -12.7% / -8.4% |

Test 2's marks, set beforehand: a steady fall across the three levels, and the highest at least 10% below the
order alone. Neither holds: the agents respond to the order, not to how bad the local news is.

### D. November 16-17: the final schedules, first analysis (superseded by E)

| model | Sanilac, 9 fitted weeks | Sanilac, first 3 | Sanilac, 5 forecast | Huron, 9 fitted weeks | Huron, first 3 | Huron, 5 forecast |
|---|---|---|---|---|---|---|
| SEIR | 68 | 100 | 406 | 66 | 92 | 252 |
| XGBoost | - | 203 | 158 | - | 232 | 258 |
| agent model, fall schedules | 77 | 228 | 286 | 77 | 119 | 200 |
| agent model, Nov 18 schedules | 77 | 336 | 261 | 77 | 220 | 234 |
| SEIR told the order (18% cut) | 68 | 197 | 203 | 66 | 164 | 180 |
| flat line | 267 | 355 | 276 | 287 | 238 | 247 |
| Forecast Hub ensemble | - | 338 | - | - | 188 | - |

The order's effect: -34.0% and -33.2% (every paired run lower; 31.1% to 37.6% under every check); time out with
others -37% in both counties; 78% of the infections removed were at gatherings and church. Fitted multiplier
1.00 and 1.19 (9% grid). On a log-scale fit, SEIR forecast better than the agent model with the order.

### E. November 17: the clean rerun (the results of record)

`run_all.sh`, one invocation, cleaned code, the same schedules; 8 h 28 min of steps on the box.

| model | Sanilac, 9 fitted weeks | Sanilac, 5 forecast | Huron, 9 fitted | Huron, 5 forecast |
|---|---|---|---|---|
| agent model, Nov 18 schedules | 77 | 261 | 77 | 234 |
| agent model, fall schedules throughout | 77 | 286 | 77 | 200 |
| SEIR | 68 | 406 | 66 | 252 |
| XGBoost | - | 158 | - | 258 |
| SEIR told the order (18% cut) | 68 | 203 | 66 | 180 |

- The last 3% grid confirmed both fitted multipliers: 1.00 (Sanilac) and 1.19 (Huron), each better than
  its neighbours 3% either side. Every main result is therefore identical to table D (the result files match).
- The order's effect: -34.0% and -33.2%, lower in every one of the 100 paired runs; between
  31.2% and 36.4% under every check. The refits in the checks gained from the finer grid (for example, Sanilac
  started with 4 infections: fit error 74 before, 53 now).
- Ranking over 5 weeks: the agent model with the order third of five in both counties: better than SEIR, worse than
  SEIR told the order (and XGBoost in Sanilac, its own fall version in Huron). On a log-scale fit SEIR forecasts better
  than it in both counties. Its infections level off as soon as the order can reach them; real infections stayed
  high until the week reported Dec 2 (Sanilac) and Dec 9 (Huron), then about halved.

## Where things are

- This repository: the method (METHODS.md), code (`src/`, `run_all.sh`), inputs (`data/`, `counties/`), the
  final schedules and their gate (`counties/*/schedules/`), results (`results/`, `counties/*/results/`), the
  report (`report/`).
- The archive (`~/Documents/Wael/epidemic-archive-2026-11-08/`), with a README: `earlier-experiments/`,
  `per-county-originals/`, `schedules-v1-2026-10-26/`, `results-v1-2026-11-09/`, `schedule-prompt-tests-2026-11/`
  (every prompt test, `GATE_REPORT_tests.txt`, the superseded runs from the box, unused situation texts, the
  final run's orchestration logs), `report-long-2026-11-16/` (the 12-page report), `removed-2026-11-17/` (the
  side tracks taken out on November 17), and `results-final-schedules-2026-11-17/` (table D's result files).
