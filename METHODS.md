# Methods

What the code does and why. Every number in the results comes from `./run_all.sh`; see
`results/RESULTS.md`.

## The test

An agent model in which an LLM wrote every resident's daily schedules, once for fall 2020 and once
after reading Michigan's November 18, 2020 order. Every model is fitted to the 9 weeks before the
order (cases reported Sep 16 - Nov 17) and forecasts the 5 weeks after it (Nov 18 - Dec 22) without
seeing them. Main county: Sanilac (40,611 residents). Replication: Huron (31,407), with the same
model, prompts and procedure; only the county inputs differ.

Sanilac and Huron passed a screen of counties in states with a dated statewide order in November
2020 (BU CUSP policy database, NYT cases, Census populations, 3-week smoothing so the Thanksgiving
reporting dip does not count): cases still rising when the order could first show up, and falling
afterwards. 14 Michigan counties passed. An earlier county (Cerro Gordo, Iowa) was set aside because
its cases fell before its order could show up.

## One rule for every model

Fix what published measurements give, take from the county's data what it measures directly, and
fit only what neither gives.

| | agent model | SEIR | XGBoost |
|---|---|---|---|
| fixed from published measurements | disease stages; each place's relative risk (measured attack rates) | the agent model's disease periods | - |
| from the data, the same for both | weekly infections, the 10-day reporting delay, the share already immune, the number infected at the start | the same | weekly cases of all 83 Michigan counties |
| fitted, by least squares on the same 9 weeks | one number: a multiplier on every place's risk | one number: the transmission rate | tree depth and number of trees, by validation on the 5 weeks before the order |
| how the fit is solved | the model is random, so each multiplier is scored on the mean of its runs: a coarse grid, then a fine grid on all 100 runs | solved exactly (it has no randomness) | trained on cases up to Nov 17 |
| knows about the order | yes, through the Nov 18 schedules | no (reference row: told an 18% cut) | no |

## Data (`data.py`)

- Cases: NYT county data, as weekly totals for Wednesday-to-Tuesday weeks (aligned with the order),
  14 weeks from Sep 16 to Dec 22, 2020. The window ends before the Dec 21 easing could show up.
- Infections = reported cases / detection rate. The detection rate is CDC's Nationwide Commercial
  Laboratory Seroprevalence Survey for Michigan against Michigan's reported cases (a survey on day t
  against cases reported by day t - 4: both count people infected before about day t - 14),
  interpolated by date: 23% to 43% over the window. Every model is scored on these infections.
- Reporting delay: 10 days from infection to a reported case (about 5 to symptoms, Lauer et al.
  2020; 3-4 from symptoms to a test; 1-2 for the result and report). SEIR and the agent model
  therefore simulate infections from Sep 6, and the order (Nov 18) can first change cases reported
  in the week of Nov 25.
- Already immune at the start: the county's cases reported before Sep 16 / the detection rate.
- Infected at the start: the data's estimate of infections in the first fitted week (reported
  Sep 16-22, so infected Sep 6-12). Both models start with these people, each at a random point of
  their infection (the share in each stage in proportion to how long the stage lasts; SEIR splits
  them between latent and infectious the same way). The 9 weeks cannot pin this number down when it
  is fitted (see Decisions), so it is taken from the data like the immune share.

## The agent model

### People
One agent per resident. Households are drawn from the ACS 2015-19 PUMS for Michigan PUMA 01600
(Tuscola, Sanilac and Huron counties), scaled to the county's 2020 census population. Each person
keeps their ACS age, sex, job, weekly hours, arrival time at work, commute and school grade;
care-home and group-home residents come from the ACS group quarters. Added: 21% of households
attend church in person (Michigan weekly attendance 33%, Pew 2014, x 63% attending in person in
September 2020, Lifeway Research); 45% of essential and 15% of other workers work weekends (so 31%
of workers work on an average weekend day, as in BLS ATUS 2018).

### Schedules (`src/schedules/`; raw LLM output, never edited)
| item | value |
|---|---|
| model | Qwen2.5-32B-Instruct (AWQ), served with vLLM; temperature 0.9, top_p 0.95; one answer per resident |
| per resident | 4 day types (weekday with school, weekday without school, Saturday, Sunday) x 4 health states (fine, mildly unwell, sick, recovering), as 48 half-hour blocks |
| places | home, work, school, shop or errand, out with others, inside the care facility |
| allowed places | from the person's own record (no work without a job, no school for non-students), enforced by the output format; one shop or errand stretch at most 4 hours |
| prompt | fixed rules, the person's record in words, and the situation (`counties/<county>/data/situation_*.txt`) |
| Nov 18 version | the same people and prompt, plus the order and the news that cases were at a record high |
| unreadable answers | re-sampled once with the same prompt (3 people in Sanilac, 1 in Huron) |

### Calendar
Schools meet in person 5 days a week (only 14% of Michigan districts were fully remote in
November 2020, MSU EPIC). Thanksgiving is a Sunday-type day without church; Nov 25 and 27 are school
holidays. From Nov 18 in the Nov 18 version, grades 9-12 and college students live their weekday
without school (the order closed in-person high school and college).

### Places (`locations.py`)
| place | how it is built | source |
|---|---|---|
| home | ACS households; group-home residents in rooms of 2 | ACS; rooms of 2 assumed |
| care home | buildings of about 100 residents; nursing staff for 3.8 nursing hours per resident-day, 8-hour shifts, 5 days a week | ACS; CMS Payroll-Based Journal (MedPAC) |
| work | employers drawn from the county's establishment sizes, split into teams of up to 10 | County Business Patterns 2020; team size assumed |
| healthcare | doctors, nurses and aides outside care homes, teams of 10 | same |
| school | the county's public schools by grade served; classrooms of 21 (to grade 5) or 27; college students in classes of 27 | NCES Common Core of Data 2019-20; NCES class sizes |
| shop | the county's shops and restaurants; one usual shop per person; retail and food workers work there | County Business Patterns 2020 |
| gathering | time out with others, in groups of 7 drawn each day from the same neighbourhood (200 neighbourhoods) | 6.4 contacts per case at social gatherings (Thompson et al. 2021) |
| church | a churchgoer's Sunday outing that starts 07:00-11:00, with their neighbourhood's congregation | rule |
| car | shared rides by ACS travel mode (carpool 2, bus 30) | ACS |

Working or schooling from home counts as home. The risk belongs to the place: a cashier at work is
in a shop, a teacher at work is in a classroom.

### Transmission (`sim.py`, `calibrate_risk.py`)
Every half hour, a healthy person's infection risk is the place's risk x the infectious share of the
people there x half an hour x the person's susceptibility (by age). Each kind of place's risk is set
so the model reproduces that place's measured secondary attack rate (SAR), computed from the real
schedules with 8,000 sampled index cases. One fitted multiplier scales all of them.

| place | measured SAR (95% range) | source |
|---|---|---|
| home | 21.1% (17.4-24.8) | Thompson et al. 2021, Clin Infect Dis 73:e754, Table 1 |
| work | 1.9% (0.0-3.9) | same |
| healthcare | 3.6% (1.0-6.9) | same |
| gathering | 5.9% (3.8-8.1) | same, social gatherings with family and friends |
| shop | 1.2% (0.3-2.1) | same, casual close contacts |
| church | 1.2% (0.3-2.1) | same, casual close contacts |
| car | 5.0% (0.3-9.8) | same, travel |
| school | 0.7% (0.3-1.6) | Hershow et al. 2021, MMWR 70:442 |
| care home | same as home | no pooled SAR exists |

### Disease
| stage | value | source |
|---|---|---|
| latent | 3 days | with 2 presymptomatic days, a 5-day incubation (Lauer et al. 2020) |
| presymptomatic | 2 days, fully infectious, healthy schedule | He et al. 2020 |
| symptomatic | mildly unwell 2 days, sick 4, recovering 4; infectiousness 1, 1, 0.3 | Cevik et al. 2021 |
| asymptomatic | 6 days at infectiousness 0.5 | Buitrago-Garcia et al. 2020; Byambasuren et al. 2020 |
| share with symptoms, by age | 29%, 21%, 27%, 33%, 40%, 49%, 63%, 69% (0-9 to 70+) | Davies et al. 2020 |
| susceptibility, by age | 0.40, 0.38, 0.79, 0.86, 0.80, 0.82, 0.88, 0.74 | Davies et al. 2020 |

Stage lengths are exponential. People follow the schedule of their health state.

## Comparison models

- SEIR (`sir.py`): the agent model's disease: latent 3 days, infectious 5.7 days (the agent model's
  average infectious time, each stage weighted by how infectious it is). Solved as differential
  equations (SciPy solve_ivp); the transmission rate fitted with SciPy least_squares from 3 starting
  values.
- XGBoost (`xgb.py`): input the last 4 weeks of cases per 100,000 (log scale), one model for each
  week ahead (1-5), trained on all 83 Michigan counties from Apr 1 to Nov 17; depth (2-4) and trees
  (100, 300, 600) chosen on the 5 weeks before the order; learning rate 0.05, subsample 0.8.
  Forecast cases are turned into infections with the same detection rate. It is not told the order.
- SEIR told the order (reference): the fitted SEIR with transmission cut 18% from Nov 18, the
  published effect of closing high-risk businesses such as bars and restaurants (Brauner et al.
  2021; 95% range -8% to 40%). Fixed in advance.
- Flat line (reference): the last fitted week, repeated.

## Fit, forecast and scores (`run_experiment.py`)

- The agent model's multiplier: a coarse grid (0.5 to 5.66 in steps of x1.41, runs 0-19), then a
  fine grid around its best (steps of 9%, all 100 runs), moved until the best is inside. The 100
  runs at the fitted multiplier are the forecast's runs, so the fit error reported is the one the
  fit minimised (the script checks this).
- Runs: seeds 0-99, the same for every version, so the version with the Nov 18 schedules is
  identical to the one without until Nov 18. Runs whose outbreak died out before the last fitted
  week are dropped from both versions: the real one had not (hundreds of infections that week).
  Recording where infections happen uses its own random stream, so it never changes a run.
- Scores: RMSE in weekly infections on the 9 fitted weeks and on the 5 predicted weeks.
- The order's effect: infections over the 5 predicted weeks, Nov 18 schedules vs no change, over
  the kept runs, and the share of them that is lower; for comparison, the same for SEIR told the
  order's 18% cut.

## Checks (each changes one thing; everything else as in the main run)

| script | question | what changes |
|---|---|---|
| `check_start.py` | who and how many are infected at the start? | start 2, 4, 8, 16, 32, 64, or the data's number all aged 20-29; the transmission level refitted with the main fit functions |
| `check_seir_params.py` | can the 9 weeks pin down more of SEIR's numbers? | all four fitted (rate, latent, infectious, start), 3 starting values of each |
| `check_place_split.py` | can the 9 weeks set each place's risk? | separate multipliers for homes and everywhere else, 0.5-2 times the fitted one (5 x 5), the same 100 runs; the middle point is the main fit |
| `check_sar.py` | is the fitted level plausible? | each place's attack rate at the fitted multiplier, against its measured range |
| `check_fit_scale.py` | does the fitting criterion matter? | both models' one number refitted on a log scale |

## The two counties

| | Sanilac | Huron | source |
|---|---|---|---|
| residents | 40,611 | 31,407 | 2020 Census |
| median age; under 18; 65+ | 45; 21.9%; 21.3% | 45; 21.6%; 21.6% | ACS PUMS (the same 3-county area) |
| care-home / group-home residents | 408 / 257 | 316 / 199 | ACS group quarters |
| employers (employees); work teams | 797 (8,651); 1,831 | 902 (10,716); 1,342 | County Business Patterns 2020 |
| shops and restaurants | 198 | 217 | County Business Patterns 2020 |
| public schools (students); classrooms | 20 (5,941); 409 | 25 (4,537); 355 | NCES Common Core of Data 2019-20 |
| care-home buildings; nursing staff | 5; 271 | 4; 210 | ACS; CMS staffing |

## Schedule quality (all residents)

How the prompt was settled: four test runs on the same 400 people (`schedules/gate/`), each followed
by a fix to the prompt or output format only: (1) a few shop stretches of 7.5-11 hours, so at most
4 hours per stretch; (2) shifts past midnight could not fit one day, so they are written as a work
stretch at each end of the day; (3) night workers worked every sick day, so the wording gives stretch
lengths in order (tested on 120 night workers); (4) children not in school are described as
children, and the fall text says colleges teach many classes online (IPEDS fall 2020).

| check | Sanilac fall | Sanilac Nov 18 | Huron fall | Huron Nov 18 | reference |
|---|---|---|---|---|---|
| correlation of weekday work with each person's ACS hours | 0.98 | 0.98 | 0.97 | 0.97 | |
| mean error per person (hours a day) | 0.10 | 0.10 | 0.11 | 0.10 | |
| employed with no weekday work | 0.2% | 0.2% | 0.3% | 0.2% | |
| workers working on an average weekend day | 33.3% | 35.6% | 33.2% | 35.3% | 31% (ATUS 2018) |
| weekday shopping and time with others away from home | 0.40 h | 0.39 h | 0.44 h | 0.40 h | about 1.2 h (ATUS 2018-19, before the pandemic) |
| students at school: school days / no-school days | 97.0% / 0% | 95.1% / 0% | 96.9% / 0% | 94.4% / 0% | |
| out on Sunday morning: churchgoers / others | 83% / 21% | 77% / 14% | 81% / 25% | 77% / 16% | |
| work on a sick day: in-person jobs / others | 24% / 27% | 14% / 16% | 21% / 26% | 13% / 15% | |
| night workers: shift in the right place / work when sick | 87-98% / 25% | 91-99% / 7% | 89-98% / 23% | 93-99% / 5% | |

Schedule files (MD5), as generated: Sanilac fall 713e85495b3d6fa1f6a84a21e78c008e, Nov 18
aa9a95ac8a2b23c790b857d6afcb9efe; Huron fall 4b206f383abe348016eea74af6c5bdf4, Nov 18
30ab2dbd9a75189e844f87d08f42671e.

## Known limitations

- One LLM, one draw per resident: the runs vary the epidemic's chance events, not the LLM's
  answers, so the ranges across runs are likely too narrow.
- The Nov 18 behaviour changes have not been checked against movement data.
- Behaviour inside places (masks, distancing, ventilation) is not in the schedules.
- Infections are estimates (Michigan's detection rate, not the county's).
- Restaurants are part of "out with others"; restaurant staff work in shops; every shop is equally busy.
- Care homes are buildings of about 100 residents, not the counties' facilities; healthcare workers
  do not see patients.
- Work from home follows the ACS (before the pandemic); every district is assumed in person;
  daycare is not modelled.
- Both counties' people come from the same 3-county ACS area, so Huron's model population is
  younger than the real county (median age 45 vs 49.6).
- Two counties and one order, chosen because cases rose into the order and fell after it.
- XGBoost learns from all 83 Michigan counties; the other models see only the county.
- Despite the prompt, the 135 Sanilac college students without a job attend class about 7 hours a
  weekday in the fall schedules (0.3% of residents); the order sends them home, which slightly
  favours the order's effect.

## Decisions and changes

- 2026-10-25: Sanilac chosen by the county screen; schedules written with a factual fall 2020
  situation (the earlier county's ordinary-life schedules had none).
- 2026-10-26: Huron added as a replication; unreadable LLM answers re-sampled instead of left at
  home; reference rows added (SEIR told the order, flat line).
- 2026-10-27: reporting delay 10 days (was 7), from published delays.
- 2026-11-07 (the professors' questions): fit SEIR directly and explain its numbers; who is infected
  at the start; can the data set each place's risk; try XGBoost.
- 2026-11-08: SEIR solved as differential equations and fitted directly; XGBoost added; the checks
  added. The starting-infection check showed the agent model's earlier fit had missed a better fit,
  and a careful least-squares fit of two numbers is not pinned down by the 9 weeks: it drifts to very
  few starting infections with fast growth (Huron: 3 people, 30% of runs dying out, a multiplier
  that puts five places' attack rates above their measured ranges), while fits nearly as good
  forecast very differently. Decision: take the number infected at the start from the data, the same
  for both models, and fit one number per model. Also: one set of 100 runs for the fit and the
  forecast; recording where infections happen never changes a run; the order's effect over the same
  5 weeks as the scores; the project reorganised into one code base, and everything rerun with
  `run_all.sh`.
