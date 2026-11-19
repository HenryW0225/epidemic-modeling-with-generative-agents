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
| November 17-18 | cleanup and the clean rerun | one main track; version 1's results of record |
| November 17-19 | version 2 | real places, the prompt cleaned, the forecast from two weeks before the order, two draws; the results of record |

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

## 8. Version 2: real places, a cleaner prompt, the forecast before the order (November 17-19)

Henry's review of the report (November 17): the forecast should not start exactly when the order does; the prompt
should be the rules in force plus each person's full profile, without the local news; places should be real; the
model should be tested for stability. Every decision below was made before any version 2 result existed.

- **Forecast**: fit on the 7 weeks Sep 16 - Nov 3, forecast the 7 weeks Nov 4 - Dec 22, so the first weeks of the
  forecast test the fall schedules alone (the order shows in reported cases from about Nov 28). The same windows for
  SEIR, XGBoost (trained to Nov 3, 1-7 weeks ahead) and SEIR told the order. The infection target still uses every
  serosurvey round, as finally published, the same for every model.
- **Prompt**: three parts only: the format and places (no rules about behaviour), the diary facts and the rules in
  force (fall rules, or the Nov 18 order with the rules it replaced; the "record high, hospitals filling up" news
  line removed: the November 12 tests had found news made no difference beyond the order), and the person's profile.
  The diary facts were kept (Henry's choice: without them the LLM gave 0.39 h a weekday with others against 0.97).
  They were recomputed from the diaries of Sep 1 - Nov 3 only, the weeks before the forecast (compare_atus.facts()),
  with takeout pickups counted as errands, as the new places count them (eating or drinking out: about one weekday
  in seven, not one in five).
- **Profile**: everything the census record says that bears on a day: the people in the household and what each
  does, the town (or countryside and nearest town), farm, car, income, the job, its industry, employer type, hours,
  usual work times (arrival from the ACS, decoded correctly: the old decoding was 15 minutes early), where the job is
  (town or county), the commute (mode, minutes, carpool), the school by name, church, caution, difficulty with
  errands.
- **Days**: the 14 of version 1 plus Thanksgiving, written by the LLM (it had used the Sunday). Labor Day uses the
  person's Saturday (no church problem).
- **Places, all from government data**: homes in their 2020 Census block (P.L. 94-171), farm households outside the
  towns; group quarters filled up to each facility's Census size; work by LODES 2019 commute flows from the home
  block group, in the person's industry and census area and within reach of their own commute time (2019, not 2020:
  LODES counts jobs held in April, and April 2020 was the lockdown; 2020 had 22% fewer restaurant jobs in Sanilac);
  schools by district and grade (NCES), private-school seats (PSS) filled nearest first; stores, restaurants,
  recreation and clinics are the county's blocks with those jobs (LODES), chosen per household and day by size and
  distance (Huff 1963); social groups of about 15 people by distance rank (Sutcliffe et al. 2012; Liben-Nowell et
  al. 2005) for visits and gatherings; congregations of about 70 (National Congregations Study) by ZIP code area;
  carpools of the ACS size. People we do not simulate (coworkers and classmates from outside the county, staff,
  riders) count as infectious as the county's own workers or students at the time.
- **New place letters**: store or errand (with takeout), doctor or hospital, eating or drinking out, visiting one
  household, a gathering of several, church, recreation; so the order's content (indoor dining closed, two
  households at most indoors, stores open) can show through. Risks: the nearest measured attack rate (Thompson et
  al. 2021) for each new kind of place.
- **Stability**: every run draws its own places and starting infections; the whole fit and forecast repeated with
  seeds 100-199; the schedules written twice (draw 2: same prompts, other seeds), with the pipeline rerun on draw 2.
- **First gate (Sanilac, 1,000 people)**: the LLM did not respond to the order (time out 1.37 h fall, 1.45 h under
  the order) and work hours correlated 0.50 with the census (pass mark 0.70). Causes: the days were described as "an
  ordinary week", ambiguous under the order (the usual week before it, or the week now?), and the profile gave only a
  start time. Fixed by "a week in this situation" and stated work times; "F" was split into eating or drinking out,
  with takeout an errand.
- **Second gate** (those fixes, before the code review's): every pass mark met (work hours now correlate 0.86 and
  0.77), but still no response to the order: eating out on 17% of healthy days under both situations although the
  order closed indoor dining; visits 22% and 22%; weekday time out 1.58 h and 1.66 h. The prompt had put the
  situation first and the person's profile last, so the rules sat far from where the days are written; in the sets
  of November 15 the rules came last (and the agents cut time with others by a third). Changed to the order Henry
  asked for: the person's profile, then the diary facts and the rules in force, then "Write this person's days in
  this situation." (the same in both sets, nothing about changing).
- **Third gate** (profile first, and every fix from the code review): still no response to the order (eating out
  13% and 12% of healthy days, visits 19% and 18%; only Thanksgiving with others fell, 73% to 58%), so the order of
  the parts was not the cause; it also made writing a third slower (the shared text can no longer be read once for
  everyone). Work hours correlated 0.65 with the census: part-time workers, told only a start time, were written
  full days (6.6 h against 2.5). Changed: the rules first again, then the profile, then the request; the order
  version now says, as facts, that the situation has changed and that the diary facts describe the weeks before the
  order (it had not said so, and the LLM kept the diaries' frequencies); everyone's usual work times again as clock
  times.
- **Fourth gate** (the final prompt): every pass mark met (work hours 0.78 and 0.80). Under the order, weekday time
  out fell from 1.75 to 1.50 h (-14%), eating out from 15% to 11% of healthy days, visits from 21% to 18%, gatherings
  from 7% to 4%, Thanksgiving with others from 75% to 58%; stores 37% to 39%. A smaller response than the November 15
  sets (about a third less time with others), which had the news of record cases and asked how the days change.
- **November 18, 08:23 UTC**: the full sets started, both draws, each set split over the 4 GPUs of the two boxes
  (shards 0-1 on one, 2-3 on the other), with identical code on both (checked by checksum).
- Found while the sets were being written (no change made): the 2020 Census puts a nursing facility and another
  institution in the same block twice in Sanilac (Sandusky: 91 nursing, 109 correctional; Marlette: 41 and 44), and
  the profile names the facility after its block, so the 193 Sanilac institution residents under 65 read "lives in a
  nursing home" (in Huron, 100 under 65 fill nursing-home places the other institutions lack). Their days are the
  facility's day either way (inside it, or at a doctor's); the simulation, as before, keeps residents under 65 apart
  from the nursing home and its staff.
- **Independent code review (before any full run)** found, and we fixed: homes drawn with replacement (a third of
  homes unused); work places out of reach of the person's commute (37-41%); the ACS arrival time decoded 15 minutes
  early; self-employed people told they work at home despite a commute; nursing homes and jails filled beyond their
  Census size; private school or home school stated as private school; farms placed in towns; impossible work days
  for very long or very short hours; "$0" incomes; churchgoers described as completely isolated; several industry
  labels; school names missing punctuation; a merge step that would have rejected identical shards.
- **The early Sanilac analysis (November 18, while Huron's schedules were being written)**: Sanilac's finished draw-1
  sets were analysed in a separate copy on the Texas box (shards 0-1), to find problems before the results of record.
  It found three:
  - The Texas box's XGBoost environment lacked scikit-learn, so XGBoost stopped. Rebuilt as on the Los Angeles box
    (Python 3.9.25, numpy 2.0.2, scipy 1.13.1, scikit-learn 1.6.1, xgboost 2.1.4); XGBoost's forecasts agree between
    the two boxes' processors to 6 parts in 100 million.
  - Restaurants carried 49.6% of infections (12.8 infections per 10,000 person-hours, against 0.55 at gatherings and
    0.08 at home). The people at a restaurant were split into groups of 7, drawn anew every half hour, and every pair
    got the social-gathering rate (5.9%), so a diner had about 24 contacts a visit and a server about 96 a shift.
    Henry's decision: restaurants follow the stores' rule (the one person you are near, casual close contacts,
    1.2%). The run before the fix is table F0.
  - The full fall set against the diaries (`compare_atus.py`, Sep 1 - Nov 3): weekdays with time out with others 47%
    (diaries 32%; version 1's sets 27%), weekend days 49% (31%), hours a day with others 1.46 and 1.90 (1.13 and
    1.14), weekdays entirely at home 13% (28%). The LLM matched the kinds of outing the facts give numbers for
    (visits on 21% of healthy days, eating out 15%) and added gatherings and recreation, on more days. The fourth
    gate had checked weekday time in shops and out with others against a cap of 1.8 h (it had 1.75 h); the diary
    comparison was not run on it. Henry's decision: keep these schedules for the November 19 meeting, report the
    difference, and fix the prompt (with the diary comparison added to the gate) in the next round.

- **The run of record (November 18-19)**: the schedules were written from 08:23 UTC on November 18 to 08:15 UTC on
  November 19 (draw 1 by 20:16), every answer readable after asking again; each county's analysis ran on one box
  (Sanilac on the Texas box, Huron on the Los Angeles box) from 20:40 UTC, draw 2's once its schedules were joined.
  `figures.py` was redrawn as three simpler figures (the model, the forecasts, the order) before it ran, so the
  draw-1 headers of `results/run_all.log` list its earlier checksum; it reads the results only. The figures, RESULTS.md
  and the report's facts were made on the Texas box from both boxes' results (`results/run_all.log`, last line).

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

### E. November 17: the clean rerun (version 1's results of record; superseded by F)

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

### F. November 18-19: version 2 (the results of record)

`run_all.sh` on the two GPU boxes, draw 1 and draw 2; figures, RESULTS.md and the report from both boxes' results.

| model | Sanilac, 7 fitted weeks | Sanilac, 7 forecast | first 3 / last 4 | Huron, 7 fitted weeks | Huron, 7 forecast | first 3 / last 4 |
|---|---|---|---|---|---|---|
| agent model, Nov 18 schedules | 51 | 308 | 253 / 344 | 36 | 355 | 292 / 396 |
| agent model, fall schedules throughout | 51 | 297 | 253 / 326 | 36 | 336 | 292 / 365 |
| SEIR | 52 | 279 | 232 / 311 | 38 | 358 | 304 / 394 |
| XGBoost | - | 429 | 305 / 503 | - | 422 | 302 / 494 |
| SEIR told the order (18% cut) | 52 | 304 | 232 / 349 | 38 | 396 | 304 / 454 |

- Sanilac: multiplier 1.6291; the order's effect -10.5% (lower in 91% of the paired runs), SEIR told the order -24.0%; real peak 787 (reported 2020-12-02). Seeds 100-199: forecast 319 / 306, effect -11.8%, multiplier 1.6291. Draw 2: forecast 330 / 317, effect -10.4%, multiplier 1.5827.
  Where (no order): visits and gatherings 35.8%, home and care homes 32.9%, work, school, health care, car 15.4%, stores, church, recreation 12.6%, eating out 3.2%
  Hours fall -> Nov 18: work -2%, school -39%, stores and errands +8%, doctor +2%, eating out -37%, visits -17%, gatherings -37%, church -1%, recreation -41%
  Start check (with the order / SEIR): 2: 1188 / 2859, 4: 817 / 1918, 8: 404 / 1077, 16: 268 / 481, 32: 242 / 270, 36: 308 / 279, 64: 372 / 381
  Attack rates at the fitted multiplier: home 29.3% (above), work 3.1% (inside), healthcare 5.3% (inside), gathering 9.2% (above), restaurant 1.9% (inside), store 1.9% (inside), church 1.9% (inside), recreation 1.9% (inside), car 7.5% (inside), school 1.1% (inside)
  Log scale: SEIR 466, agent model 479 / 482
  SEIR, four numbers fitted: fit 14.4, forecast 5,884
- Huron: multiplier 1.5376; the order's effect -10.1% (lower in 86% of the paired runs), SEIR told the order -22.2%; real peak 737 (reported 2020-12-09). Seeds 100-199: forecast 365 / 349, effect -9.0%, multiplier 1.5376. Draw 2: forecast 373 / 357, effect -9.2%, multiplier 1.5827.
  Where (no order): visits and gatherings 34.8%, home and care homes 28.7%, stores, church, recreation 20.1%, work, school, health care, car 13.4%, eating out 3.0%
  Hours fall -> Nov 18: work -2%, school -39%, stores and errands +9%, doctor -11%, eating out -34%, visits -17%, gatherings -38%, church +0%, recreation -41%
  Start check (with the order / SEIR): 2: 502 / 1682, 4: 369 / 993, 8: 203 / 461, 16: 196 / 235, 32: 306 / 336, 36: 355 / 358, 64: 419 / 446
  Attack rates at the fitted multiplier: home 28.4% (above), work 2.9% (inside), healthcare 5.1% (inside), gathering 8.7% (above), restaurant 1.8% (inside), store 1.8% (inside), church 1.8% (inside), recreation 1.8% (inside), car 7.3% (inside), school 1.1% (inside)
  Log scale: SEIR 460, agent model 412 / 423
  SEIR, four numbers fitted: fit 20.8, forecast 4,321

- Every model missed the size of the November wave (no forecast reached half of the peak). Started from the same
  number of infections, the agent model with the order beat SEIR in 13 of 14 tests (all but Sanilac's main run).
  Fitting on a log scale was worse for both models in Sanilac; in Huron the agent model beat SEIR on it (412 / 423
  against 460). The 7 weeks cannot separate homes from everywhere else (splits that fit almost as well forecast 205
  to 435 in Sanilac, 265 to 474 in Huron).

### F0. November 18: version 2, Sanilac before the restaurant fix (superseded by F)

The early Sanilac analysis (section 8): draw-1 schedules, seeds 0-99, restaurants in groups of 7 at the
social-gathering rate; result files in the archive (`v2-before-restaurant-fix-2026-11-18/`).

| model | Sanilac, 7 fitted weeks | Sanilac, 7 forecast weeks |
|---|---|---|
| agent model, Nov 18 schedules | 42 | 283 |
| agent model, fall schedules throughout | 42 | 255 |
| SEIR | 52 | 279 |
| XGBoost | - | 429 |
| SEIR told the order (18% cut) | 52 | 304 |

- Fitted multiplier 0.612 (99 of 100 runs kept); the order's effect -14.7% (lower in 92% of the paired runs); SEIR
  told the order -24.0%.
- Where infections happened (no change): restaurants 49.6%, gatherings 20.6%, homes 19.3%, stores 4.1%, work 2.7%.
- Real infections rose to 787 in the week reported Dec 2, then halved; every model was below them from the week
  reported Nov 18 to the week reported Dec 2.

## Where things are

- This repository: the method (METHODS.md), code (`src/`, `run_all.sh`), inputs (`data/`, `counties/`), the
  final schedules and their gate (`counties/*/schedules/`), results (`results/`, `counties/*/results/`), the
  report (`report/`).
- The archive (`~/Documents/Wael/epidemic-archive-2026-11-08/`), with a README: `earlier-experiments/`,
  `per-county-originals/`, `schedules-v1-2026-10-26/`, `results-v1-2026-11-09/`, `schedule-prompt-tests-2026-11/`
  (every prompt test, `GATE_REPORT_tests.txt`, the superseded runs from the box, unused situation texts, the
  final run's orchestration logs), `report-long-2026-11-16/` (the 12-page report), `removed-2026-11-17/` (the
  side tracks taken out on November 17), `results-final-schedules-2026-11-17/` (table D's result files),
  `version1-final-2026-11-17/` (version 1's final schedules, results of record and report) and
  `v2-before-restaurant-fix-2026-11-18/` (table F0's result files).
