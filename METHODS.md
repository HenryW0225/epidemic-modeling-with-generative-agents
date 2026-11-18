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
| fitted, by least squares on the same 9 weeks | one number: a multiplier on every place's risk | one number: the transmission rate | tree depth and number of trees, by validation on the 5 weeks before the order |
| how the fit is solved | the model is random, so each multiplier is scored on the mean of its runs: a coarse grid, then grids of 9% and 3% steps on all 100 runs | solved exactly (it has no randomness) | trained on cases up to Nov 17 |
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
  Sep 16-22, so infected Sep 6-12). The agent model places each at a random point of their
  infection (a stage picked in proportion to its length, a uniform share of it left); SEIR splits them
  between latent and infectious in proportion to its two periods. The 9 weeks cannot pin this number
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

Each person keeps their ACS age, sex, weekly hours, arrival time at work, commute, school grade (under
25), difficulty doing errands alone (ACS DOUT: 5% of people 15-64, 20% of those 75+) and whether
the household has a car (ACS VEH: 5% of people have none); jobs are grouped into 22 occupations.
Institutional group quarters (the ACS does not say which kind): residents 65+ live in care homes,
younger residents (about half, a few of them children) in their own facility, and none of them go to school;
group-home residents = the other group quarters. Added, each from its own random stream so the rest is unchanged:
- church: 12% of households attend in person every Sunday (fall 2020 time-use diaries: a place of
  worship on 12% of non-metropolitan Sundays, Sep 1-Nov 17; 95% range 6-19%);
- weekend work: 66% of essential and 22% of other workers usually work 6 days a week including the
  weekend, so that, as the schedules spread such a week (Saturday 99%, Sunday 38%), about 35% of
  workers work on an average weekend day, as in the diaries (35%, 95% range 24-47%);
- college students' classes this autumn: all online 46%, some online 28%, none 26% (IPEDS Fall
  Enrollment 2020, all degree-granting institutions);
- caution this autumn, shared by a household: Gallup's question on in-person contact with people
  outside the household (Gallup Panel, Oct 19-Nov 1 2020: completely, mostly or partially isolated,
  isolated a little, no attempt), whose answers Gallup reports by party, weighted by the county's
  2020 presidential vote (Michigan Manual): 6, 22, 29, 18 and 25%.

### Schedules (`src/schedules/`; raw LLM output, never edited)
| item | value |
|---|---|
| model | Qwen3.8-27B-FP8 (revision c3a462cc), vLLM 0.32.0 offline engine; temperature 0.9, top_p 0.95; one answer per resident; one copy of the model on each of two RTX 4090 (48 GB) |
| per resident | 14 days: an ordinary week when well (Monday to Sunday), a student's weekday without school, and a weekday and a weekend day when mildly unwell, sick and recovering; each an ordered list of stretches (place, the clock time it ends), turned into 48 half-hour blocks |
| places | home, work, working from home (home in the simulation), school, shop or errand, out with others, inside the care facility |
| allowed places | from the person's own record (no work without a job, no school for non-students, care-home residents only inside the facility or out with others), enforced by the output format; one shop or errand stretch at most 4 hours |
| prompt | fixed rules; the person's record in words (household, job and hours as clock times, commute, church, caution, errands, car); facts on how people in rural areas and small towns spent their days that autumn, all from the time-use diaries of Sep 1-Nov 17 2020 (how often and how long people were with others, where, at what time of day, shopping, days at home, whole days worked from home); the situation (`counties/<county>/data/situation_*.txt`) |
| Nov 18 version | the same people, rules and facts; the situation adds a summary of the order and the news that cases were at a record high, and asks how the person's days change |
| unreadable answers | re-sampled with the same prompt until readable, up to 30 tries: 243 and 241 in Sanilac, 152 and 172 in Huron (at most 12 tries); none left |

### Calendar
Schools meet in person 5 days a week (only 14% of Michigan districts were fully remote in
November 2020, MSU EPIC). On Labor Day (Sep 7) and Thanksgiving everyone lives their own Sunday, without church;
Nov 25 and 27 are school holidays. From Nov 18 in the Nov 18 version, grades 9-12 and college students live their
weekday without school (the order closed in-person high school and college). This is the only change the
model makes for the order; everything else comes from the Nov 18 schedules. On a day without school for a
student (a school holiday, or remote classes), their unwell days have no school either.

### Places (`locations.py`)
| place | how it is built | source |
|---|---|---|
| home | ACS households; group-home residents in rooms of 2 | ACS; rooms of 2 assumed |
| care home | residents 65+ of an institution (up to 100 residents); nursing staff for 3.8 nursing hours per resident-day, 8-hour shifts, 5 days a week; the institution's younger residents have their own facility of the same kind, without nursing staff | ACS; CMS Payroll-Based Journal (MedPAC) |
| work | employers drawn from the county's establishment sizes, split into teams of up to 10 | County Business Patterns 2020; team size assumed |
| healthcare | doctors, nurses and aides outside care homes, teams of up to 10 | same |
| school | the county's public schools by grade served; classrooms of 21 (to grade 5) or 27; college students in classes of 27 | NCES Common Core of Data 2019-20; NCES class sizes |
| shop | the county's shops and restaurants, each with its size class; one usual shop per person and a workplace for retail and food workers, both chosen in proportion to staff size; each half hour the people in a shop are paired: a casual close contact is the one person you are near | County Business Patterns 2020 (establishments by employment class) |
| gathering | time out with others: each half hour, a neighbourhood's residents who are out with others are split into groups of 7, in an order drawn each day; households placed in 200 neighbourhoods at random in each run | 6.4 contacts per case at social gatherings (Thompson et al. 2021) |
| church | a churchgoer's Sunday outing with others that starts 07:00-10:30, with their neighbourhood's congregation, paired each half hour as in shops | rule |
| car | shared rides by ACS travel mode (taxi and other 2, bus and light rail 30, train, subway and ferry 40); drivers have no contact on the way | ACS |

Working or schooling from home counts as home. The risk belongs to the place: a cashier at work is
in a shop, a teacher at work is in a classroom.

### Transmission (`sim.py`, `calibrate_risk.py`)
Each kind of place has a risk (a transmission rate per day together) and one fitted multiplier
scales all of them. Every half hour a healthy person gains exposure = risk x (sum of the
infectiousness of the people there / number of people there) x 1/48 day; infectiousness is 1
(presymptomatic, mild, sick), 0.5 (asymptomatic) or 0.3 (recovering). Exposure adds up over the 48
half hours and the commute; the chance of infection that day is 1 - exp(-susceptibility x exposure),
with susceptibility by age. Each risk is set so the model reproduces that place's measured secondary
attack rate (SAR), computed from the fall schedules: 8,000 sampled index cases, starting on a random
day of the first 8 weeks, and their contacts on their healthy schedules, with the same exposure rule and the same
groups (an index case at a gathering, church or shop they did not visit when healthy joins a group of the usual
size drawn from the people there). Care homes and other institutions are not households, so they are not part
of the household calibration; they use the home rate.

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

Stage lengths are exponential with these means. People follow the schedule of their health state.
The model moves people between stages once a day, so a stage lasts a whole number of days, on
average about half a day longer than its mean.

## Comparison models

- SEIR (`sir.py`): the agent model's disease: latent 3 days, infectious 6.6 days in Sanilac and 6.8 in Huron (the agent model's
  average infectious time as it runs, with people moving between stages once a day, each stage
  weighted by how infectious it is; `sim.mean_infectious_days`). Solved as differential equations (SciPy
  solve_ivp); the transmission rate fitted with SciPy least_squares from 3 starting values.
- XGBoost (`xgb.py`): input the last 4 weeks of cases per 100,000 (log scale), one model for each
  week ahead (1-5), trained on all 83 Michigan counties from Apr 1 to Nov 17; depth (2-4) and trees
  (100, 300, 600) chosen on the 5 weeks before the order; learning rate 0.05, subsample 0.8.
  Forecast cases are turned into infections with the last fitted week's detection rate, the latest a forecaster had
  on Nov 17 (the later weekly rates come from serosurveys taken after Nov 17). It is not told the order.
  Populations for all 83 counties come from one file (`data/mi_county_pop2020.csv`), which differs
  from the census count in county.json by 1 resident in Sanilac and 9 in Huron.
- SEIR told the order (reference): the fitted SEIR with transmission cut 18% from Nov 18, the
  published effect of closing high-risk businesses such as bars and restaurants (Brauner et al.
  2021; 95% range -8% to 40%). Fixed in advance.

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
| care-home residents (65+); other institution residents; group-home residents | 215; 193; 257 | 176; 140; 199 | ACS group quarters |
| care homes; nursing staff | 5; 143 | 4; 117 | built from the residents; CMS staffing |
| workers; working from home | 16,926; 719 | 12,879; 509 | ACS PUMS |
| employers (employees) in the county | 797 (8,651) | 902 (10,716) | County Business Patterns 2020 |
| work teams; healthcare teams | 1,755; 188 | 1,255; 130 | built from the employers |
| shops and restaurants | 198 | 217 | County Business Patterns 2020 |
| public schools (enrolment) | 20 (5,941) | 25 (4,537) | NCES Common Core of Data 2019-20 |
| students in the model: pre-K to 12; college | 7,055; 630 | 4,741; 463 | ACS PUMS |
| classrooms in the model (college classes) | 397 (24) | 320 (18) | built from the students |
| churchgoers; no car; difficulty doing errands (15+) | 11.6%; 5.0%; 7.4% | 11.6%; 4.8%; 8.0% | drawn; ACS VEH; ACS DOUT |

The model's pre-K to grade 12 students go to the public schools that serve their grade, in
proportion to enrolment.

## Schedule quality (all residents)

How the prompt was settled (2026-11-11 and 12): the earlier sets, one typical day per day type, had
about an eighth of the diaries' weekday time with others and too many errands, and putting the
diaries' averages in their prompt did not help. A whole week per person fixed how often things happen;
facts from the diaries set the level; each household's caution gives the spread between people
(without it nearly every adult went out with others 2-3 days a week; with it 19% of adults have no
outing in their week, and the most cautious almost none). Versions were tested on the same 1,000 Sanilac people and
chosen by rules written before each test (tests and their prompts in the archive).

Against the time-use diaries (`src/schedules/compare_atus.py`: Sep 1-Nov 17 2020, non-metropolitan,
not holidays; the full fall sets; a half-hour schedule cannot show visits under about 15 minutes). The prompt's
facts come from these diaries, so this checks the calibration (the LLM followed the facts); it is not an independent
validation. What the facts do not give: each person's week, the spread between people, and the response to the
order.

| | Sanilac | Huron | diaries |
|---|---|---|---|
| weekday: days with time with others (15 min or more) | 27% | 28% | 28% |
| weekday: hours a day with others | 0.86 | 0.87 | 0.97 |
| weekend: days with time with others (15 min or more) | 33% | 34% | 29% |
| weekend: hours a day with others | 1.01 | 1.02 | 1.09 |
| weekday: days with a shop or errand; hours | 27%; 0.34 | 27%; 0.34 | 27%; 0.27 |
| weekend: days with a shop or errand; hours | 31%; 0.43 | 31%; 0.42 | 30%; 0.41 |
| days entirely at home: weekday; weekend | 23%; 37% | 24%; 38% | 28%; 30% |
| Sundays at church | 12% | 12% | 12% |
| weekday work time at home | 6% | 6% | 13% (95% range 4%-24%) |
| when people are away, by 2-hour period (correlation): weekday / weekend | 0.93 / 0.80 | 0.93 / 0.80 | |

Pass marks missed (the same in both counties): the weekend timing (correlation 0.80; the diaries' time away
includes travel and outdoor places, which schedules do not have: travel is added in the simulation, time outdoors
near home is home), work from home (6%, inside the diaries' 95% range from 48 diaries), and the most common weekday
(a day entirely at home, which can only be written one way; among weekdays with time away the most common is
shared by about 5%).

Checks on the full sets (`src/schedules/gate.py`'s definitions; Sunday morning = 08:00-13:00):

| check | Sanilac fall | Sanilac Nov 18 | Huron fall | Huron Nov 18 |
|---|---|---|---|---|
| correlation of weekday work with each person's ACS hours | 0.92 | 0.92 | 0.93 | 0.92 |
| mean difference from ACS hours (hours a day) | +0.64 | +0.64 | +0.62 | +0.62 |
| employed with no weekday work | 0.1% | 0.2% | 0.1% | 0.1% |
| workers at work on an average weekend day | 35.0% | 35.9% | 35.0% | 35.4% |
| students at school: school days / no-school days | 99.3% / 0.0% | 94.8% / 0.0% | 99.0% / 0.0% | 94.4% / 0.0% |
| out on Sunday morning: churchgoers / others | 99% / 12% | 99% / 9% | 100% / 12% | 98% / 9% |
| work on a mildly unwell weekday: in-person jobs / others | 93% / 98% | 91% / 97% | 93% / 98% | 91% / 97% |
| work on a sick weekday: in-person jobs / others | 0.3% / 0.5% | 0.2% / 0.7% | 0.2% / 0.5% | 0.3% / 0.8% |
| weekday hours in shops and with others | 1.14 | 0.83 | 1.15 | 0.84 |
Sanilac: adults with no outing 19.0%; days out by caution [0.11, 0.64, 2.16, 2.84, 2.95]; college hours by mode [0.72, 2.71, 4.27]
Sanilac: hours with others fall -> Nov 18: {'fall': 0.88, 'nov18': 0.55, 'change': -37}
Sanilac base: re-sampled 243 (most tries 3), unparsed 0, 14.9 h
Sanilac pol: re-sampled 241 (most tries 5), unparsed 0, 18.0 h
Huron: adults with no outing 19.2%; days out by caution [0.11, 0.69, 2.2, 2.87, 3.02]; college hours by mode [0.79, 2.66, 4.21]
Huron: hours with others fall -> Nov 18: {'fall': 0.89, 'nov18': 0.56, 'change': -37}
Huron base: re-sampled 152 (most tries 5), unparsed 0, 8.1 h
Huron pol: re-sampled 172 (most tries 12), unparsed 0, 13.9 h

Schedule files (MD5), after the re-sample of unreadable answers and never edited: Sanilac fall
7430ffe7aecf2fc6fe40543d02119fdc, Nov 18 0d19de2912b5f1f3423c1da284421848; Huron fall
3d64725f1fb3a2e6a4eda23d197947cb, Nov 18 bff611cca0cbe67499a355b63685880d.

## Known limitations

- One LLM, one draw per resident: the runs vary the epidemic's chance events, not the LLM's
  answers, so the ranges across runs are likely too narrow.
- The Nov 18 behaviour changes have not been checked against movement data.
- The Nov 18 prompt has both the order and the news that cases were at a record high, so the effect
  cannot be split between them.
- Behaviour inside places (masks, distancing, ventilation) is not in the schedules.
- Infections are estimates (Michigan's detection rate, not the county's).
- The reporting delay is a fixed 10 days for everyone, not a distribution.
- Restaurants are part of "out with others"; restaurant staff work in shops.
- Care homes hold an institution's residents 65+ (up to 100), not the counties' facilities; healthcare
  workers do not see patients.
- Every school district is assumed in person; daycare is not modelled.
- Both counties' people are drawn from the same 3-county ACS records, each weighted to its own county's
  2020 Census profile; jobs, hours and commutes are the 3-county area's.
- Two counties and one order, chosen because cases rose into the order and fell after it: the selection used the
  case curves, which favours any model that expects a slowdown after November 18 (the agent model with the order,
  SEIR told the order). Counties chosen without looking at their curves are the next test.
- The level of everyday activity is calibrated to the fall 2020 diaries (published by BLS in 2021); several other
  sources were also published after November 2020 (2020 Census, County Business Patterns 2020, the attack-rate
  meta-analysis, IPEDS fall 2020). None contains these counties' cases after November 17, but a forecaster on
  November 17, 2020 would have had earlier versions.
- Thanksgiving is an ordinary Sunday for everyone (no extra family gatherings).
- XGBoost learns from all 83 Michigan counties; the other models see only the county.
- Church and caution are drawn independently, so 0.6% of residents live in households that are both completely
  isolated and churchgoing; the LLM sends 97% of them to church on Sunday morning and otherwise keeps them at home.
- The forecast level depends on the number infected at the start and on the fitting criterion (on a log scale SEIR
  forecasts better than the agent model with the order); the order's effect stays between 31% and 37%.
- With the November 18 schedules the agent model's infections level off as soon as the order can reach them; real
  infections stayed high for two to three more weeks, then halved.

How the method got here, every earlier version and its results: [PROJECT_HISTORY.md](PROJECT_HISTORY.md).
