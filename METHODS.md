# Methods

What the code does and why. Every number in the results comes from `./run_all.sh`; see
`results/RESULTS.md`.

## The test

An agent model in which an LLM wrote every resident's daily schedules, once for fall 2020 and once
after reading Michigan's November 18, 2020 order, and every resident lives in real places. Every model
is fitted to the 7 weeks of cases reported Sep 16 - Nov 3 and forecasts the 7 weeks Nov 4 - Dec 22
without seeing them; the order took effect two weeks into the forecast, so its first weeks test the
fall schedules alone. Main county: Sanilac (40,611 residents). Replication: Huron (31,407), with the
same model, prompts and procedure; only the county inputs differ.

Sanilac and Huron passed a screen of counties in states with a dated statewide order in November
2020 (BU CUSP policy database, NYT cases, Census populations), with rules fixed before the screen was
run: 25,000 to 125,000 residents; one statewide order, none other in the 4 weeks before or 3 weeks
after; cases (smoothed over 3 weeks so the Thanksgiving reporting dip does not count) rising into the
week after the order, peaking 1 to 3 weeks after it, then falling at least 25%; no one-week spikes
from prison or college outbreaks. 78 counties passed, 14 in Michigan. Sanilac had the cleanest shape
of the 14 (rising until the week after the order, then halving) and is the size of the earlier
county, so its schedules cost the same GPU time. Huron, its neighbour, passed the same screen and
shares its census area and state rules. The earlier county (Cerro Gordo, Iowa) fails the screen: its
cases peaked before its order could show up.

## One rule for every model

Fix what published measurements give, take from the county's data what it measures directly, and
fit only what neither gives.

| | agent model | SEIR | XGBoost |
|---|---|---|---|
| fixed from published measurements | disease stages; each place's relative risk (measured attack rates); the 10-day reporting delay | the agent model's disease periods; the same delay | - |
| from the data, the same for both | weekly infections, the share already immune, the number infected at the start | the same | weekly cases of all 83 Michigan counties |
| fitted, by least squares on the same 7 weeks | one number: a multiplier on every place's risk | one number: the transmission rate | tree depth and number of trees, by validation on the 5 weeks before the forecast |
| how the fit is solved | the model is random, so each multiplier is scored on the mean of its runs: a coarse grid, then grids of 9% and 3% steps on all 100 runs | solved exactly (it has no randomness) | trained on cases up to Nov 3 |
| knows about the order | yes, through the Nov 18 schedules | no (reference row: told an 18% cut) | no |

## Data (`data.py`)

- Cases: NYT county data, as weekly totals for Wednesday-to-Tuesday weeks (aligned with the order),
  14 weeks from Sep 16 to Dec 22, 2020. The window ends before the Dec 21 easing could show up.
- Infections = reported cases / detection rate. The detection rate is CDC's Nationwide Commercial
  Laboratory Seroprevalence Survey for Michigan against Michigan's reported cases (a survey on day t
  against cases reported by day t - 4: both count people infected before about day t - 14),
  interpolated by date: 23% to 43% over the window. Every model is scored on these infections. The
  rates use every survey round as finally published, including rounds published after the forecast
  starts; the same for every model.
- Reporting delay: 10 days from infection to a reported case (about 5 to symptoms, Lauer et al.
  2020; 3-4 from symptoms to a test; 1-2 for the result and report). SEIR and the agent model
  therefore simulate infections from Sep 6, and the order (Nov 18) can first change cases reported
  in the week of Nov 25.
- Already immune at the start: the county's cases reported before Sep 16 / the detection rate.
- Infected at the start: the data's estimate of infections in the first fitted week (reported
  Sep 16-22, so infected Sep 6-12). The agent model places each at a random point of their
  infection (a stage picked in proportion to its length, a uniform share of it left); SEIR splits them
  between latent and infectious in proportion to its two periods. The fitted weeks cannot pin this number
  down when it is fitted (PROJECT_HISTORY.md, November 8), so it is taken from the data like the immune share.

## The agent model

### People
One agent per resident. Households are drawn from the ACS 2015-19 PUMS for Michigan PUMA 01600
(Tuscola, Sanilac and Huron counties), scaled to the county's 2020 census population. That area is
three counties, so its household weights are first adjusted to the county's own 2020 Census profile:
the number of households, the shares of residents under 18 and 65+, of households with children, and
of households of one person aged 65+ (exponential tilting, the raking form of calibration weighting;
Deville and Sarndal 1992). Drawn populations against the Census:

| | Sanilac | Census | Huron | Census |
|---|---|---|---|---|
| households | 16,797 | 16,781 | 14,097 | 14,048 |
| under 18; 65+ | 21.4%; 21.9% | 21.4%; 22.0% | 18.6%; 26.6% | 19.0%; 26.2% |
| households with children; one person 65+ | 25.4%; 14.0% | 25.5%; 14.4% | 21.8%; 16.8% | 22.0%; 17.2% |
| median age | 46.0 | 45.3 | 49.0 | 49.6 |

Each person keeps their ACS age, sex, relationship in the household, occupation (22 groups) and industry, class of
worker (employee, government, self-employed), weekly hours, arrival time at work (JWAP, decoded by the PUMS data
dictionary), commute (mode, minutes, people in the car), school grade and public or private school (under 25),
difficulty doing errands alone (DOUT), and the household's car (VEH), income (HINCP, in 2019 dollars) and farm (AGS:
sales of farm products of $1,000 or more). Institutional group quarters (the ACS does not say which kind) fill the
county's facilities by their 2020 Census sizes; none of their residents go to school. Added, each from its own
random stream so the rest is unchanged:
- church: 12% of households attend in person every Sunday (fall 2020 time-use diaries: a place of
  worship on 12% of non-metropolitan Sundays, Sep 1-Nov 3);
- weekend work: 66% of essential and 22% of other workers usually work at weekends too (set on November 14 so that
  about 35% of workers worked on an average weekend day, as in the fall 2020 diaries);
- college students' classes this autumn: all online 46%, some online 28%, none 26% (IPEDS Fall
  Enrollment 2020, all degree-granting institutions);
- caution this autumn, shared by a household: Gallup's question on in-person contact with people
  outside the household (Gallup Panel, Oct 19-Nov 1 2020: completely, mostly or partially isolated,
  isolated a little, no attempt), whose answers Gallup reports by party, weighted by the county's
  2020 presidential vote (Michigan Manual): 6, 22, 29, 18 and 25%.

### Schedules (`src/schedules/`; raw LLM output, never edited)
| item | value |
|---|---|
| model | Qwen3.8-27B-FP8 (revision c3a462cc), vLLM 0.32.0 offline engine; temperature 0.9, top_p 0.95; one answer per resident, with a seed of its own; RTX 4090 (48 GB) GPUs, each set split over four of them |
| per resident | 15 days: a week in the situation when well (Monday to Sunday), Thanksgiving, a student's weekday without school, and a weekday and a weekend day when mildly unwell, sick and recovering; each an ordered list of stretches (place, the clock time it ends), turned into 48 half-hour blocks |
| places | home (also outdoors alone or with the household), work, working from home, school, store or errand (picking up takeout included), doctor or hospital, eating or drinking out, visiting one other household, a gathering of several households, church, recreation with others, inside the care facility |
| allowed places | from the person's own record (no work without a job, no school for non-students or at the weekend, church only for churchgoers, institution residents only inside the facility or at a doctor's), enforced by the output format |
| prompt | the format and the places (no rules about behaviour); the person's profile (household and what each member does, town, farm, car, income, job, industry, employer type, hours, usual work times, where the job is, commute, school, church, caution, errands); the diary facts (how people in rural areas and small towns spent their days, September to early November 2020: how often and how long they were with others, where, at what time of day, errands, days at home, whole days worked from home; `compare_atus.facts()`); the rules in force (`counties/<county>/data/situation_*.txt`); "Write this person's days in this situation." |
| Nov 18 version | the same people, profiles and diary facts; the rules are the order's, after the ones it replaced |
| two draws | every set written twice, with other sampling seeds (draw 2: stability) |
| unreadable answers | asked again with the same prompt and a seed moved on, up to 30 times |

### Calendar
Schools meet in person 5 days a week (only 14% of Michigan districts were fully remote in
November 2020, MSU EPIC). Thanksgiving is its own generated day; on Labor Day (Sep 7) everyone lives their own
Saturday; Nov 25 and 27 are school holidays. From Nov 18 in the Nov 18 version, grades 9-12 and college students live
their weekday without school (the order closed in-person high school and college). This is the only change the
model makes for the order; everything else comes from the Nov 18 schedules. On a day without school for a student
(a school holiday, or remote classes), their unwell days have no school either.

### Places (`prepare_places.py`, `schedules/places.py`, `locations.py`)
Fixed for every run, and part of each person's prompt (`schedules/places.py`):

| place | how it is assigned | source |
|---|---|---|
| home | each household takes one occupied home in its 2020 Census block; farm households (ACS sales of farm products of $1,000 or more) one outside the cities and villages | 2020 Census (P.L. 94-171) |
| group quarters | the county's facilities filled up to their Census size: people 65+ in an institution the nursing facilities first, then the other institutions | same |
| work | the block of a job held by a resident of the same block group, in the person's industry group and (as their ACS record says) inside or outside their census area, within reach of their own commute time (10-60 mph by road vehicle, 4 mph on foot, 15 by bicycle, in a straight line); the self-employed alike, except farmers on a farm and those whose commute is 5 minutes or less, who work where they live | LODES 2019 (April 2020 was the lockdown) |
| school | a regular school of the district, teaching the grade, in proportion to enrolment (the nearest one when the district has none); ACS private-school pupils take the county's private-school seats nearest first; the rest are at a private school elsewhere or home-schooled | NCES CCD and PSS 2019-20 |

Drawn anew in every run (`locations.py`):

| place | how it is built | source |
|---|---|---|
| home | households; group-home residents in rooms of 2 | rooms of 2 assumed |
| care home | a nursing facility's residents with nursing staff for 3.8 nursing hours per resident-day (8-hour shifts, 5 days a week): the residents who do nursing-care work in that block, the rest unsimulated; other institutions' residents together, without staff | CMS Payroll-Based Journal (MedPAC) |
| work | the work block's jobs in teams of up to 10, the residents who work there spread over the teams, the rest of each team unsimulated coworkers | LODES 2019; team size assumed |
| healthcare | the county's blocks with health-care jobs (nursing facilities apart): staff in teams of up to 10 as at work; a patient (M) joins one team of the clinic their household picked that day | LODES 2019 |
| school | classrooms by school and grade (21 to grade 5, 27 from grade 6) with the school's teachers (education workers whose job is within 1.5 miles of it); classes outside the county and at college filled with unsimulated classmates | NCES class sizes |
| store, restaurant, recreation | the county's blocks with retail, food-service and arts-and-recreation jobs; each household picks one of each kind for the day, a bigger and nearer one more likely (jobs / miles^2); every half hour the people there (customers and staff on shift) are split, in an order drawn each day, into pairs: at a public place a casual close contact is the one person you are near | LODES 2019; Huff 1963; Thompson et al. 2021 |
| gathering | social groups of about 15 people (whole households, the first one at random, the next by distance rank with chance 1/rank); a visit (V) is to one household of the group, preferably with someone home, together with whoever of it is home; a gathering (G) is the group's members out at that time | Sutcliffe et al. 2012; Liben-Nowell et al. 2005 |
| church | congregations of about 70: the churchgoing households of a ZIP code area; paired each half hour | National Congregations Study (median congregation) |
| car | carpools of the ACS size (JWRIP) with others going to the same work block; bus riders 30 to a bus; empty seats unsimulated riders; only on days at work | ACS |

People we do not simulate (coworkers, staff, classmates and riders who live outside the county) are as infectious as
Michigan's people at the time (`outside.py`, since version 3; version 2 took them to be as infectious as the county's
own workers at work or students at school, `OUTSIDE=0`). Michigan's infections a day are the state's weekly reported
cases (NYT) divided by the same detection rate as the county's, moved back by the 10-day reporting delay and spread
evenly over the week; the share infectious on a day counts the infections of the days from 3 to 3 + the infectious
time (6.6 days in Sanilac, 6.8 in Huron) before it, over Michigan's population; at work and at school this is times
the share of an infection's infectiousness spent there against a healthy person's (0.64 and 0.56 in Sanilac, 0.63 and
0.55 in Huron: the stages' lengths and infectiousness, and how much work or school the residents' own schedules keep
on mild, sick and recovering weekdays). Only weeks reported in full before the forecast starts are used; later days
keep the last known week's level, so a forecast uses nothing a forecaster would not have had then. Nothing is fitted.
The risk belongs to the place: a cashier at work is among the store's people, a teacher at work in a classroom.

### Transmission (`sim.py`, `calibrate_risk.py`)
Each kind of place has a risk (a transmission rate per day together) and one fitted multiplier
scales all of them. Every half hour a healthy person gains exposure = risk x (sum of the
infectiousness of the people there, unsimulated members included / number of people there) x 1/48 day;
infectiousness is 1 (presymptomatic, mild, sick), 0.5 (asymptomatic) or 0.3 (recovering). Exposure adds up over the
48 half hours and the commute; the chance of infection that day is 1 - exp(-susceptibility x exposure),
with susceptibility by age. Each risk is set so the model reproduces that place's measured secondary
attack rate (SAR), computed from the fall schedules on one draw of the places: 8,000 sampled index cases, starting
on a random day of the first 8 weeks, living the days of their health state, and their contacts on their healthy
schedules, with the same exposure rule and the same groups (an index case in a venue they did not visit when
healthy joins a group of the usual size drawn from the people there). Care homes and other institutions are not
households, so they use the home rate.

| place | measured SAR (95% range) | source |
|---|---|---|
| home | 21.1% (17.4-24.8) | Thompson et al. 2021, Clin Infect Dis 73:e754, Table 1 |
| work | 1.9% (0.0-3.9) | same |
| healthcare | 3.6% (1.0-6.9) | same |
| gathering (visits and gatherings) | 5.9% (3.8-8.1) | same, social gatherings with family and friends |
| restaurant | 1.2% (0.3-2.1) | same, casual close contacts (the people at other tables and the staff) |
| store | 1.2% (0.3-2.1) | same, casual close contacts |
| church | 1.2% (0.3-2.1) | same, casual close contacts |
| recreation | 1.2% (0.3-2.1) | same, casual close contacts |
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

Stage lengths are exponential with these means. People follow the schedule of their health state.
The model moves people between stages once a day, so a stage lasts a whole number of days, on
average about half a day longer than its mean.

## Comparison models

- SEIR (`sir.py`): the agent model's disease: latent 3 days, infectious 6.6 days in Sanilac and 6.8 in Huron (the agent model's
  average infectious time as it runs, with people moving between stages once a day, each stage
  weighted by how infectious it is; `sim.mean_infectious_days`). Solved as differential equations (SciPy
  solve_ivp); the transmission rate fitted with SciPy least_squares from 3 starting values.
- XGBoost (`xgb.py`): input the last 4 weeks of cases per 100,000 (log scale), one model for each
  week ahead (1-7), trained on all 83 Michigan counties from Apr 1 to Nov 3; depth (2-4) and trees
  (100, 300, 600) chosen on the 5 weeks before the forecast; learning rate 0.05, subsample 0.8.
  Forecast cases are turned into infections with the last fitted week's detection rate (the forecast weeks' own
  rates are not used). It is not told the order.
  Populations for all 83 counties come from one file (`data/mi_county_pop2020.csv`), which differs
  from the census count in county.json by 1 resident in Sanilac and 9 in Huron.
- SEIR told the order (reference): the fitted SEIR with transmission cut 18% from Nov 18, the
  published effect of closing high-risk businesses such as bars and restaurants (Brauner et al.
  2021; 95% range -8% to 40%). Fixed in advance.
- SEIR with infections from outside (reference, `outside.py`): new infections beta S [(1 - eps) I / N + eps x
  Michigan's share infectious, as the agent model's], with eps the share of the residents' contact, weighted by each
  place's risk, that is with people we do not simulate in the agent model's places (one draw, the healthy week: 0.048
  in Sanilac, 0.058 in Huron); the rate refitted. Also told the order.

## Fit, forecast and scores (`run_experiment.py`)

- The agent model's multiplier: a coarse grid (0.5 to 5.66 in steps of x1.41, runs 0-19), then a
  grid of 9% steps around its best and a last grid of 3% steps around that (all 100 runs), each moved
  until the best is inside: the multiplier is known to about 1.5%, close to SEIR's exact fit. The 100
  runs at the fitted multiplier are the forecast's runs, so the fit error reported is the one the
  fit minimised (the script checks this).
- Runs: seeds 0-99, the same for every version, so the version with the Nov 18 schedules is
  identical to the one without until Nov 18. Runs whose outbreak died out before the last fitted
  week are dropped from both versions: the real one had not (hundreds of infections that week).
  Recording where infections happen uses its own random stream, so it never changes a run.
- Runs: each run also draws its own details of the places (locations.py: coworkers, classmates, social groups,
  congregations, carpools, the stores and clinics households pick each day) and its own starting infections.
- Scores: RMSE in weekly infections on the 7 fitted weeks and on the 7 predicted weeks; the report also splits the
  predicted weeks into the 3 before the order can reach reported cases (reported Nov 4-24, when the two versions are
  identical) and the 4 after (`report/facts.py`).
- The old test: the same with version 1's windows, every model fitted to the 9 weeks to Nov 17 and forecasting the
  5 weeks from the order, Nov 18 - Dec 22 (`FIT_END=2020-11-18` for `run_experiment.py` and `xgb.py`; results with
  `_fit1118` in their names).
- Stability: the whole fit and forecast repeated with seeds 100-199 (other starting infections and other places),
  and with the second draw of the schedules (the same prompts, other sampling seeds; its own place risks).
- The order's effect: infections over the 7 predicted weeks, Nov 18 schedules vs no change, over
  the kept runs, and the share of them that is lower; for comparison, the same for SEIR told the
  order's 18% cut.

## Checks (each changes one thing; everything else as in the main run)

| script | question | what changes |
|---|---|---|
| `check_start.py` | who and how many are infected at the start? | start 2, 4, 8, 16, 32, 64, or the data's number all aged 20-29; the transmission level refitted with the main fit functions |
| `check_seir_params.py` | can the 7 weeks pin down more of SEIR's numbers? | all four fitted (rate, latent, infectious, start), 3 starting values of each |
| `check_place_split.py` | can the 7 weeks set each place's risk? | separate multipliers for homes and everywhere else, 0.5-2 times the fitted one (5 x 5), the same 100 runs; the middle point is the main fit |
| `check_sar.py` | is the fitted level plausible? | each place's attack rate at the fitted multiplier, against its measured range |
| `check_fit_scale.py` | does the fitting criterion matter? | both models' one number refitted on a log scale |
| `SEASON=1` (`run_experiment.py`) | does transmission that follows the season help? | every risk, and SEIR's rate, times 1 + 0.267 cos(2 pi (days since Jan 1) / 365.25), Gavenčiak et al. 2022 (PLoS Comput Biol 18:e1010435): 42.1% lower at the summer trough than on Jan 1, nothing fitted (`season.py`); on the main test and the old test (`run_experiment_season.npz`, `run_experiment_season_fit1118.npz`). Tried as the main run on Nov 20 and not kept: it fits the 7 weeks better, but on the old test every model with it overshoots December far more (PROJECT_HISTORY.md section 9) |
| `FIT_END=2020-11-18` (`run_experiment.py`, `xgb.py`) | does the start of the forecast matter? | version 1's windows: fitted to Nov 17, forecasting the 5 weeks from the order |
| `OUTSIDE=0` (`run_experiment.py`) | what do the infections from outside change? | the people we do not simulate as infectious as the county's own workers at work or students at school, as in version 2, on both tests (`run_experiment_nooutside.npz`, `run_experiment_nooutside_fit1118.npz`) |

## The two counties

| | Sanilac | Huron | source |
|---|---|---|---|
| residents | 40,611 | 31,407 | 2020 Census |
| households; Census blocks with homes; farm households | 16,797; 1,858; 5.7% | 14,097; 1,732; 5.8% | ACS PUMS; 2020 Census (P.L. 94-171); ACS AGS |
| residents of institutions, 65+; under 65; of group homes | 215; 193; 257 | 176; 140; 199 | ACS group quarters |
| the Census's places: nursing facilities; other institutions; group homes (blocks, with their places) | 4 (215); 2 (153); 17 (144) | 5 (245); 1 (40); 16 (140) | 2020 Census |
| nursing homes with residents 65+ in the model; nursing staff (residents + unsimulated) | 4; 94 + 50 | 2; 34 + 83 | CMS staffing |
| workers; working from home; self-employed working where they live | 16,926; 719; 609 | 12,879; 509; 492 | ACS PUMS |
| workers whose job is outside the county | 5,354 (32%) | 2,835 (22%) | LODES 2019 |
| blocks with stores; restaurants; recreation; clinics | 88; 45; 8; 48 | 73; 56; 15; 50 | LODES 2019 |
| public schools in the county (enrolment); private schools (enrolment) | 19 (5,888); 1 (54) | 24 (4,503); 6 (374) | NCES CCD and PSS 2019-20 |
| pupils pre-K to 12; of them at a private school elsewhere or home-schooled; college students | 7,055; 753; 630 | 4,741; 119; 463 | ACS PUMS |
| schools the pupils attend (in or near the county) | 28 | 31 | NCES |
| churchgoers; no car; difficulty doing errands (15+) | 11.6%; 5.0%; 7.4% | 11.6%; 4.8%; 8.0% | drawn; ACS VEH; ACS DOUT |

One run's groupings (`locations.assign`, seed 0; every run draws its own):

| | Sanilac | Huron |
|---|---|---|
| work teams; health-care teams (their resident staff); teachers; store, restaurant and recreation staff | 5,542; 80 (236); 288; 1,255 | 3,914; 143 (261); 209; 775 |
| classrooms (college classes included) | 1,025 | 811 |
| social groups (people in each, on average); congregations | 2,496 (16.1); 70 | 1,945 (16.0); 54 |
| carpools and buses | 1,363 | 990 |

The survey area has more people in group quarters than these counties' Census counts (Sanilac: 408 institution
residents for 368 places, 257 group-home residents for 144; Huron: 316 for 285, 199 for 140): places.py fills each
facility up to its size, largest first, and spreads the rest over the facilities. In Sanilac two nursing facilities
share their block with another institution (Sandusky, Marlette), and in Huron 100 residents under 65 fill the
nursing facilities' places the other institutions lack; the simulation keeps residents under 65 apart from the
residents 65+ and their nursing staff.

## Schedule quality (all residents)

How the prompt was settled (2026-11-17 and 18): four tests on the same 1,000 Sanilac people with `gate.py`'s pass
marks, and an independent code review before the full sets (PROJECT_HISTORY.md section 8; every test's report in
`counties/sanilac/schedules/gate/GATE_REPORT.txt`). The final test checked weekday time in shops and out with
others against a cap of 1.8 hours; the comparison with the diaries below was not run on it, and the full sets miss
several of its pass marks.

Against the time-use diaries (`src/schedules/compare_atus.py`: Sep 1 - Nov 3 2020, the window of the prompt's facts;
non-metropolitan; not holidays; the full fall sets of draw 1; a half-hour schedule cannot show visits under about 15
minutes). The prompt's facts come from these diaries, so this checks the calibration; it is not an independent
validation.

| | Sanilac | Huron | diaries |
|---|---|---|---|
| weekday: days with time with others (15 min or more) | 47% | 46% | 30% |
| weekday: hours a day with others | 1.46 | 1.45 | 1.13 |
| weekend: days with time with others (15 min or more) | 49% | 48% | 29% |
| weekend: hours a day with others | 1.90 | 1.84 | 1.14 |
| weekday: days with a shop or errand; hours | 40%; 0.42 | 39%; 0.42 | 32%; 0.24 |
| weekend: days with a shop or errand; hours | 39%; 0.47 | 38%; 0.47 | 35%; 0.39 |
| days entirely at home: weekday; weekend | 13%; 28% | 15%; 29% | 28%; 29% |
| Sundays at church | 12% | 12% | 12% |
| weekday work time at home | 5% | 5% | 13% (95% range 3%-26%) |
| when people are away, by 2-hour period (correlation): weekday / weekend | 0.97 / 0.88 | 0.98 / 0.88 |  |

The LLM matched the kinds of outing the facts give numbers for (visits to another home on 21% of healthy days and
eating out on 15%; the facts: nearly one weekday in four at someone else's home, about one in seven eating out) and
added gatherings (7%) and recreation (7%), on more days: more days have time with others, and fewer weekdays are spent
entirely at home. The schedules have no category for travel or for other places away from home (the diaries' 1.0 and
0.4 hours a weekday); the LLM gives that time to work, errands and time with others.

Sanilac, pass marks missed: weekday: share with any with others (47% vs 32%); weekday: hours shops, errands (0.42 vs 0.24); weekend: share with any with others (49% vs 31%); weekend: hours with others (1.90 vs 1.14); weekend: when people are away (correlation) (0.88); work from home, share of weekday work time (5% vs 13%)
Huron, pass marks missed: weekday: share with any with others (46% vs 32%); weekday: hours shops, errands (0.42 vs 0.24); weekend: share with any with others (48% vs 31%); weekend: hours with others (1.84 vs 1.14); weekend: when people are away (correlation) (0.88); work from home, share of weekday work time (5% vs 13%)

Checks on the full sets (`src/schedules/gate.py`'s definitions). Draw 1:

| check | Sanilac fall | Sanilac Nov 18 | Huron fall | Huron Nov 18 |
|---|---|---|---|---|
| correlation of weekday work with each person's ACS hours | 0.78 | 0.78 | 0.78 | 0.78 |
| mean difference from ACS hours (hours a day) | +0.57 | +0.58 | +0.60 | +0.54 |
| employed with no weekday work | 0.1% | 0.2% | 0.2% | 0.2% |
| workers at work on an average weekend day | 40.1% | 41.5% | 39.6% | 41.2% |
| students at school: school days / no-school days | 98.8% / 0.0% | 89.1% / 0.0% | 98.8% / 0.0% | 89.7% / 0.0% |
| churchgoers at church on Sunday | 100% | 100% | 100% | 100% |
| work on a mildly unwell weekday: in-person jobs / others | 90% / 92% | 91% / 91% | 90% / 93% | 90% / 90% |
| work on a sick weekday: in-person jobs / others | 1.3% / 0.9% | 2.2% / 1.1% | 1.6% / 0.9% | 2.0% / 1.1% |
| weekday hours in shops and out with others (gate cap 1.8) | 1.78 | 1.49 | 1.78 | 1.50 |
| healthy days with: store / restaurant / visit / gathering / recreation | 37% / 15% / 21% / 7% / 7% | 39% / 11% / 17% / 4% / 6% | 37% / 15% / 21% / 7% / 7% | 39% / 12% / 17% / 4% / 6% |
| healthy days with any outing (church included); hours a day | 63%; 1.96 | 58%; 1.62 | 63%; 1.94 | 58%; 1.61 |
| Thanksgiving with others (visit, gathering or eating out) | 73% | 56% | 72% | 56% |

Draw 2 (the same prompts, other sampling seeds):

| check | Sanilac fall | Sanilac Nov 18 | Huron fall | Huron Nov 18 |
|---|---|---|---|---|
| correlation of weekday work with each person's ACS hours | 0.77 | 0.78 | 0.79 | 0.79 |
| mean difference from ACS hours (hours a day) | +0.60 | +0.57 | +0.58 | +0.56 |
| employed with no weekday work | 0.2% | 0.2% | 0.1% | 0.2% |
| workers at work on an average weekend day | 40.4% | 41.3% | 39.9% | 41.0% |
| students at school: school days / no-school days | 98.5% / 0.0% | 89.6% / 0.0% | 98.7% / 0.0% | 89.1% / 0.0% |
| churchgoers at church on Sunday | 100% | 100% | 100% | 100% |
| work on a mildly unwell weekday: in-person jobs / others | 90% / 92% | 91% / 90% | 89% / 92% | 91% / 90% |
| work on a sick weekday: in-person jobs / others | 1.3% / 0.8% | 2.1% / 1.5% | 1.4% / 1.1% | 2.1% / 1.1% |
| weekday hours in shops and out with others (gate cap 1.8) | 1.78 | 1.48 | 1.78 | 1.50 |
| healthy days with: store / restaurant / visit / gathering / recreation | 37% / 15% / 21% / 7% / 7% | 39% / 11% / 17% / 4% / 6% | 36% / 15% / 21% / 7% / 7% | 39% / 12% / 17% / 4% / 6% |
| healthy days with any outing (church included); hours a day | 63%; 1.95 | 58%; 1.62 | 63%; 1.93 | 58%; 1.62 |
| Thanksgiving with others (visit, gathering or eating out) | 73% | 55% | 72% | 56% |

Sanilac: adults with no outing in their healthy week 18.6%; days with time out with others by caution (completely isolated ... no attempt) [0.16, 0.75, 3.71, 4.5, 4.91]; college students' weekday hours at school by mode (all online, some online, none) [0.33, 2.02, 3.09]
Sanilac: hours a day, fall -> Nov 18: work 2.55 -> 2.50 (-2%), school 0.91 -> 0.56 (-39%), stores and errands 0.40 -> 0.43 (+8%), doctor 0.00 -> 0.00 (+2%), eating out 0.25 -> 0.16 (-37%), visits 0.86 -> 0.71 (-17%), gatherings 0.28 -> 0.18 (-37%), church 0.03 -> 0.03 (-1%), recreation 0.14 -> 0.08 (-41%)
Sanilac base: re-asked 382 (most tries 4), unreadable 0, 12.6 GPU-hours
Sanilac pol: re-asked 456 (most tries 6), unreadable 0, 13.9 GPU-hours
Sanilac base_d2: re-asked 411 (most tries 5), unreadable 0, 12.9 GPU-hours
Sanilac pol_d2: re-asked 459 (most tries 9), unreadable 0, 14.0 GPU-hours
Huron: adults with no outing in their healthy week 19.3%; days with time out with others by caution (completely isolated ... no attempt) [0.18, 0.71, 3.67, 4.52, 4.96]; college students' weekday hours at school by mode (all online, some online, none) [0.28, 1.99, 3.17]
Huron: hours a day, fall -> Nov 18: work 2.51 -> 2.45 (-2%), school 0.78 -> 0.48 (-39%), stores and errands 0.40 -> 0.43 (+9%), doctor 0.00 -> 0.00 (-11%), eating out 0.25 -> 0.17 (-34%), visits 0.84 -> 0.70 (-17%), gatherings 0.28 -> 0.17 (-38%), church 0.03 -> 0.03 (+0%), recreation 0.13 -> 0.08 (-41%)
Huron base: re-asked 275 (most tries 5), unreadable 0, 9.6 GPU-hours
Huron pol: re-asked 312 (most tries 6), unreadable 0, 10.7 GPU-hours
Huron base_d2: re-asked 247 (most tries 4), unreadable 0, 9.6 GPU-hours
Huron pol_d2: re-asked 311 (most tries 5), unreadable 0, 10.6 GPU-hours

Schedule files, never edited (MD5): counties/sanilac/schedules/sched_base.npy: 07a5eb73d45736449054123bde5b2636; counties/sanilac/schedules/sched_pol.npy: 007f72bd5844656eef8937c6ae6a254d; counties/sanilac/schedules/sched_base_d2.npy: 9d0a8f3f44f9721409db6301cbddc7c7; counties/sanilac/schedules/sched_pol_d2.npy: 8efde4cfe237d4b6a7108777b7d5fe3a; counties/huron/schedules/sched_base.npy: 350d7c12f171d1596ede662957b69302; counties/huron/schedules/sched_pol.npy: 1315f23fd5b71428539a3ac120673e36; counties/huron/schedules/sched_base_d2.npy: 9697851470d2869d418138966fd8c7a9; counties/huron/schedules/sched_pol_d2.npy: 97ed78a78caa2c4c5fdc080f7f705771.

## Known limitations

- The fall schedules describe one typical week, the same from September to November, and the fitted weeks were
  flat for five weeks and then rose fast: every model fitted to them (the agent model and SEIR alike) grew too slowly
  for the November wave. More contact does not explain the rise: in the 2020 diaries the share of days with time with
  others away from home was 33% in September, 30% in October and 19% on Nov 1-17 (`compare_atus.facts()` with
  `WINDOW` set to each month). Transmission that follows the season fits the rise better but makes every model
  overshoot December far more on the old test (PROJECT_HISTORY.md section 9), so it is not used.
- Infections from outside the county do not explain the fast rise of late October: from the week reported Oct 14 to
  the week reported Nov 4, cases rose 8.1-fold in Sanilac and 7.2-fold in Huron but 2.8-fold in Michigan. With them
  the fit is about the same as without, while the forecasts improve (PROJECT_HISTORY.md section 10). During a
  forecast Michigan's level is held at the last week reported before it, so it follows neither the state's later
  rise nor its fall in December.
- No model catches the December fall: real infections halved after the week reported Dec 2 (Sanilac) and Dec 9
  (Huron), while the agent model's and SEIR's forecasts were still rising (XGBoost's fell from the first week, far
  below the wave).
- The forecast depends strongly on the number infected at the start, which the 7 fitted weeks cannot pin down
  (`check_start.py`): from 2 to 64 instead of the data's 36, the agent model's error with the order ranges from 206
  to 347 in Sanilac and 181 to 392 in Huron (SEIR: 270 to 2,859 and 235 to 1,682); started the same way, the agent
  model beat SEIR in 12 of 14 tests (not from 32 in Sanilac, 302 against 270, or from 16 in Huron, 270 against 235).
  Both models fit best from 2; from there the agent model forecasts better than from the data's number (213 and 181
  against 262 and 329) and SEIR far worse (2,859 and 1,682 against 279 and 358). Both keep the data's number.
- One LLM (Qwen3.8-27B) and two draws of its answers: the second draw tests the LLM's own randomness, not another
  model's habits.
- How strongly the agents respond to the order depends on how plainly the prompt states the change: stating the
  rules alone, the LLM barely changed the days (gates 1-3, PROJECT_HISTORY.md section 8); saying that the situation
  changed that day, and that the diary facts describe the weeks before it, gave the response used here. The Nov 18
  behaviour changes have not been checked against movement or survey data.
- The diary facts in the prompt set the level of everyday activity; without them the LLM's people spend far less
  time with others than the diaries show.
- Behaviour inside places (masks, distancing, ventilation) is not in the schedules.
- Stores, restaurants, church and recreation use the attack rate of casual close contacts: the people one eats
  with are not a group of their own (a household that eats out together also meets at home). People we do not
  simulate are as infectious as the county's own workers or students at the time.
- Infections are estimates (Michigan's detection rate, not the county's), and the reporting delay is a fixed
  10 days for everyone, not a distribution.
- The ACS does not say which kind of institution a resident lives in: residents 65+ fill the nursing facilities
  first, and the profile names the facility after its block, so 193 Sanilac residents under 65 (in blocks shared
  by a nursing facility and another institution) read "lives in a nursing home". Their days are the facility's
  either way, and the simulation keeps them apart from the nursing home's residents 65+ and staff; `diagnose.txt`'s
  table of who gets infected groups them by the same label (all 408 Sanilac institution residents under "nursing-home
  resident").
- Every school district is assumed in person until the order (then high schools and colleges online); daycare is
  not modelled.
- Both counties' people are drawn from the same 3-county ACS records, each weighted to its own county's 2020
  Census profile; hours, arrival times and commute times are the 3-county area's, the places are each county's own.
- Social groups, congregations, work teams and carpools are drawn (no data says who meets whom); every run draws
  its own, and the stability run repeats the fit with 100 other draws.
- Two counties and one order, chosen because cases rose into the order and fell after it: the selection used the
  case curves, which favours any model that expects a slowdown after November 18 (the agent model with the order,
  SEIR told the order). Counties chosen without looking at their curves are the next test.
- The level of everyday activity is calibrated to the fall 2020 diaries (published by BLS in 2021); several other
  sources were also published after November 2020 (2020 Census, LODES 2019, the attack-rate meta-analysis, IPEDS
  fall 2020). None contains these counties' cases after November 3, but a forecaster on November 3, 2020 would have
  had earlier versions.
- XGBoost learns from all 83 Michigan counties; the other models see only the county.

How the method got here, every earlier version and its results: [PROJECT_HISTORY.md](PROJECT_HISTORY.md).
