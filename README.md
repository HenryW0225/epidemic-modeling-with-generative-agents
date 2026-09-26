# epidemic-modeling-with-generative-agents

Prototype for the *Infectious Disease Transmission Modeling with Generative AI Agents*
project (El Khateeb & Kottegoda). Implements the proposal's Workflow figure and the
two experimental scenarios, and compares both against the classical compartmental
baseline.

## What is here

```
src/sir.py              deterministic + stochastic SEIR (the Objective 2 baseline)
src/run_sir_baseline.py figures 1-3: calibration, fade-out, conditioning
src/abm.py              schedule-driven agent-based model
src/run_scenarios.py    figures 4-5: Scenario 1 and Scenario 2 vs SIR
data/schedule_bank.json 45 LLM-authored day plans, one per (role, health, prevalence)
```

```bash
python3 src/run_sir_baseline.py   # ~3 s
python3 src/run_scenarios.py      # ~3 min, single core
```

Requires numpy, scipy, matplotlib. No API key, no GPU, no network.

## Honest description of the LLM component

The proposal calls one LLM per agent per day to write a 48-slot schedule. That is
not affordable at the stated replicate count (see below), so this prototype uses an
**offline decision bank**: schedules were authored once by an LLM for each
(role, observable health, perceived prevalence) state and are looked up at runtime.

This is the strategy used by arXiv 2606.06360 (decision banks) and GenWorld
(arXiv 2606.27650, policy compilation), and is what the proposal's Problem 2 calls a
surrogate. It is **not** live per-agent reasoning. What that costs us:

- one model instead of the four an architecture comparison would need
- no per-agent prompt variation, so between-agent behavioural diversity is
  bounded by the size of the bank
- no prompt-sensitivity analysis

What it preserves: genuinely LLM-written schedules, the full 48-slot structure,
and a faithful implementation of the three Scenario 1 feedback conditions.

## Design notes

**The three Scenario 1 conditions differ only in which parts of the lookup key the
agent may read.** That is the entire implementation:

| condition | key |
|---|---|
| no feedback | `(role, well, low)` regardless of true state |
| own symptoms | `(role, actual_health, low)` |
| local cases | `(role, actual_health, actual_prevalence_band)` |

**Agents never see their compartment.** Exposed, presymptomatic and asymptomatic
agents all look `well` to themselves, which is what drives silent spread. Only
`IS` agents read as `mild` or `ill`.

**Mandatory lockdown constrains the world, not the agent**: closed location types
are rewritten to `HOME` in the resolved schedule, matching how the proposal
describes it. Voluntary distancing instead lets each agent drop its own
discretionary blocks with a personal propensity.

**Calibration.** `measure_R0` seeds a single index case in a naive population and
counts unique secondary infections over its infectious period; `calibrate_kappa`
bisects the global transmission scale until that matches the target. Common random
numbers are used during the search, otherwise the bisection chases Monte Carlo
noise (the standard error on R0 at 400 trials is ~0.08).

## Results

Seasonal influenza parameters from the proposal's Table: R0 = 1.28, latent 1 day,
infectious 6 days, N = 500, 100 replicates, 10 seeds, conditioned on take-off.

### Baseline (figures 1-3)

Deterministic final size 40.3%. Stochastic fade-out probability:

| seeds | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| P(fizzle) | 0.77 | 0.56 | 0.25 | 0.02 | 0.00 |

Theory (`1/R0` for a Markovian SEIR) gives 0.78 at one seed. **Seeding a single
infective and averaging 400 replicates gives a mean peak of 2.9; averaging only
the runs that took off gives 12.7.** Replicates must be conditioned on take-off.

### Scenario 1 (figure 4)

| condition | major | final size | peak | peak day |
|---|---|---|---|---|
| no feedback | 96/100 | 37.5% | 35.8 | 27 |
| own symptoms | 68/100 | 18.0% | 19.2 | 24 |
| local cases | 48/100 | 13.1% | 15.0 | 15 |

No-feedback final size (37.5%) sits against the deterministic SIR value (40.3%),
which is the internal validation check the proposal specifies.

### Scenario 2 (figure 5)

Novel virus, measured R0 = 2.52, behavioural baseline held at symptom-driven
isolation so that only policy varies.

| condition | major | final size | peak |
|---|---|---|---|
| no policy | 99/100 | 53.6% | 66.2 |
| mandatory lockdown | 94/100 | 18.4% | 24.1 |
| voluntary distancing | 97/100 | 41.3% | 47.9 |
| lockdown + voluntary | 89/100 | 19.5% | 25.2 |

## Known caveats

1. **Lockdown fires early.** With 10 seeds the 2%-symptomatic trigger is reached
   around day 4, so the lockdown arm is close to preemptive and its absolute
   effect is flattering. Raise `lockdown_trigger` or seed a growing outbreak.
2. **The ABM peaks higher and earlier than the matched SEIR** despite equal R0 and
   equal final size. Expected: contact rates are heterogeneous across roles, so
   early spread runs through high-contact agents faster than a mean-field model
   with the same average R0 predicts.
3. **Behavioural diversity is bounded by the bank.** 45 entries cannot express the
   within-role variation a live per-agent LLM would produce.
4. **N = 500 is small.** Run-to-run spread is several times any plausible
   behavioural effect, which is why 100 replicates and take-off conditioning are
   both necessary.
