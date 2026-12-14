# Results

Written by `src/summarize.py` from the result files; `results/box_log_2026-11-24.txt` and `results/box_log_v3_2026-11-25.txt` (version 3, the results of record) and `results/run_all.log` (version 2 and XGBoost) record when they were made, the code version and the checksums of the inputs.

Infections per week = reported cases (NYT) / detection rate (CDC Michigan serosurvey). Every model is fitted to the 7 weeks reported Sep 16 - Nov 3, 2020, and forecasts the 7 weeks Nov 4 - Dec 22; Michigan's order took effect on Nov 18, two weeks into the forecast. The agent model's forecast is the mean of its runs (100 per version, paired by seed; runs whose outbreak died out before the last fitted week are dropped). The people the residents meet whom we do not simulate (coworkers and classmates from outside the county, other riders, nursing staff from elsewhere) are as infectious as Michigan's people at the time (version 3, `src/outside.py`); SEIR given the same infections from outside is a reference.

## Forecast error (RMSE, infections per week)

| model | Sanilac, 7 fitted weeks | Sanilac, 7 predicted weeks | Huron, 7 fitted weeks | Huron, 7 predicted weeks |
|---|---|---|---|---|
| agent model, Nov 18 schedules | 52 | 262 | 35 | 329 |
| agent model, fall schedules throughout | 52 | 252 | 35 | 308 |
| SEIR | 52 | 279 | 38 | 358 |
| XGBoost | - | 429 | - | 422 |
| reference: SEIR told the order (18% cut) | 52 | 304 | 38 | 396 |
| reference: SEIR with the same infections from outside | 52 | 278 | 37 | 347 |
| reference: the same, told the order | 52 | 308 | 37 | 386 |

## From the data, fitted, and the order's effect

| | Sanilac | Huron |
|---|---|---|
| from the data, both models: share already immune | 0.99% | 1.98% |
| from the data, both models: infected at the start | 36 | 36 |
| SEIR, fitted: transmission rate per day (R0) | 0.2036 (1.35) | 0.1903 (1.29) |
| agent model, fitted: multiplier on every place's risk | 1.5827 | 1.4938 |
| from the data: Michigan's share infectious on the first and last simulated day (held from the last week reported before the forecast) | 0.166%, 0.818% | 0.170%, 0.836% |
| from the schedules: infectiousness at work, at school, of an infection against a healthy person's | 0.64, 0.56 | 0.63, 0.55 |
| from the places: SEIR's share of contact with people we do not simulate | 0.048 | 0.058 |
| agent model: runs kept (outbreak still going in the last fitted week) | 100 of 100 | 100 of 100 |
| effect of the order on infections over the 7 predicted weeks: agent model, Nov 18 schedules | -10.5% (lower in 94% of the kept runs) | -9.5% (lower in 92% of the kept runs) |
| the same for SEIR told an 18% cut in transmission | -24.0% | -22.2% |
| XGBoost: tree depth, trees (chosen by validation) | 3, 100 | 3, 100 |

## Weekly infections: real and forecast

Sanilac (weeks by the date cases were reported):

| week | 09-16 | 09-23 | 09-30 | 10-07 | 10-14 | 10-21 | 10-28 | 11-04 | 11-11 | 11-18 | 11-25 | 12-02 | 12-09 | 12-16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 36 | 8 | 15 | 12 | 26 | 81 | 222 | 391 | 351 | 562 | 731 | 787 | 398 | 329 |
| agent model, Nov 18 schedules | 43 | 48 | 61 | 77 | 94 | 119 | 154 | 198 | 245 | 292 | 328 | 347 | 354 | 363 |
| agent model, fall schedules throughout | 43 | 48 | 61 | 77 | 94 | 119 | 154 | 198 | 245 | 292 | 342 | 397 | 431 | 472 |
| SEIR | 37 | 46 | 58 | 72 | 90 | 112 | 138 | 171 | 210 | 257 | 313 | 377 | 450 | 531 |
| XGBoost |  |  |  |  |  |  |  | 185 | 148 | 120 | 108 | 109 | 84 | 71 |
| SEIR told the order | 37 | 46 | 58 | 72 | 90 | 112 | 138 | 171 | 210 | 257 | 276 | 273 | 281 | 287 |
| SEIR with the same infections from outside | 39 | 47 | 58 | 71 | 86 | 107 | 135 | 174 | 214 | 259 | 307 | 359 | 413 | 468 |
| the same, told the order | 39 | 47 | 58 | 71 | 86 | 107 | 135 | 174 | 214 | 259 | 272 | 263 | 265 | 265 |

Huron (weeks by the date cases were reported):

| week | 09-16 | 09-23 | 09-30 | 10-07 | 10-14 | 10-21 | 10-28 | 11-04 | 11-11 | 11-18 | 11-25 | 12-02 | 12-09 | 12-16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 36 | 19 | 15 | 37 | 26 | 39 | 164 | 347 | 370 | 555 | 475 | 722 | 737 | 357 |
| agent model, Nov 18 schedules | 36 | 38 | 45 | 55 | 67 | 83 | 106 | 141 | 169 | 201 | 223 | 238 | 246 | 259 |
| agent model, fall schedules throughout | 36 | 38 | 45 | 55 | 67 | 83 | 106 | 141 | 169 | 201 | 234 | 275 | 293 | 320 |
| SEIR | 34 | 40 | 48 | 57 | 67 | 80 | 94 | 111 | 130 | 151 | 176 | 203 | 234 | 266 |
| XGBoost |  |  |  |  |  |  |  | 105 | 167 | 139 | 123 | 116 | 100 | 79 |
| SEIR told the order | 34 | 40 | 48 | 57 | 67 | 80 | 94 | 111 | 130 | 151 | 156 | 148 | 147 | 146 |
| SEIR with the same infections from outside | 35 | 40 | 47 | 55 | 64 | 76 | 94 | 118 | 141 | 166 | 191 | 217 | 243 | 268 |
| the same, told the order | 35 | 40 | 47 | 55 | 64 | 76 | 94 | 118 | 141 | 166 | 169 | 160 | 159 | 156 |

## Inside the agent model (no change unless stated; `diagnose.txt` has the full tables)

- Sanilac, where infections happen: gathering 35.6%, home 28.9%, store 10.1%, work 8.1%, care home 4.3%, healthcare 4.0%, restaurant 3.1%, school 2.3%, recreation 1.7%, car 1.6%, church 0.3%
- Sanilac, hours per day, healthy residents, fall 2020 -> after the order (school: high school and college students get their weekday without school): work 2.55 -> 2.50 (-2%), school 0.91 -> 0.56 (-39%), stores and errands 0.40 -> 0.43 (+8%), doctor 0.00 -> 0.00 (+2%), eating out 0.25 -> 0.16 (-37%), visits 0.86 -> 0.71 (-17%), gatherings 0.28 -> 0.18 (-37%), church 0.03 -> 0.03 (-1%), recreation 0.14 -> 0.08 (-41%)
- Huron, where infections happen: gathering 34.0%, home 25.0%, store 17.3%, work 8.2%, healthcare 4.1%, care home 4.0%, restaurant 2.9%, recreation 1.6%, school 1.5%, car 1.1%, church 0.2%
- Huron, hours per day, healthy residents, fall 2020 -> after the order (school: high school and college students get their weekday without school): work 2.51 -> 2.45 (-2%), school 0.78 -> 0.48 (-39%), stores and errands 0.40 -> 0.43 (+9%), doctor 0.00 -> 0.00 (-11%), eating out 0.25 -> 0.17 (-34%), visits 0.84 -> 0.70 (-17%), gatherings 0.28 -> 0.17 (-38%), church 0.03 -> 0.03 (-0%), recreation 0.13 -> 0.08 (-41%)

## Stability

The whole fit and forecast repeated: with seeds 100-199 (other starting infections, coworkers, classmates, friends and the places picked each day; `run_experiment_seeds100.npz`), and with the second draw of the schedules (the same prompts, other sampling seeds; its own place risks, `risk_values_d2.json`; `run_experiment_d2.npz`).

| | Sanilac: main run | Sanilac: seeds 100-199 | Sanilac: draw 2 | Huron: main run | Huron: seeds 100-199 | Huron: draw 2 |
|---|---|---|---|---|---|---|
| agent model, fitted: multiplier | 1.5827 | 1.5376 | 1.5827 | 1.4938 | 1.4100 | 1.4938 |
| runs kept | 100 of 100 | 100 of 100 | 100 of 100 | 100 of 100 | 100 of 100 | 100 of 100 |
| RMSE, 7 fitted weeks | 52 | 51 | 52 | 35 | 36 | 34 |
| RMSE, 7 predicted weeks: Nov 18 schedules | 262 | 294 | 262 | 329 | 369 | 352 |
| RMSE, 7 predicted weeks: fall schedules throughout | 252 | 281 | 251 | 308 | 355 | 333 |
| effect of the order on infections over the 7 predicted weeks | -10.5% | -9.7% | -9.3% | -9.5% | -8.0% | -9.6% |

- Sanilac, each place's risk per day together (draw 1, `calibrate_risk.py`): home 0.3837, care home 0.3837, work 0.2273, healthcare 4.341, school 0.4818, store 1.965, restaurant 1.744, gathering 1.68, church 1.654, recreation 2.138, car 2.862
- Sanilac, each place's risk per day together (draw 2, `calibrate_risk.py`): home 0.3777, care home 0.3777, work 0.2212, healthcare 4.574, school 0.463, store 1.994, restaurant 1.747, gathering 1.678, church 1.657, recreation 2.146, car 3.029
- Huron, each place's risk per day together (draw 1, `calibrate_risk.py`): home 0.3188, care home 0.3188, work 0.2272, healthcare 3.374, school 0.421, store 3.269, restaurant 1.762, gathering 1.619, church 1.503, recreation 2.046, car 2.093
- Huron, each place's risk per day together (draw 2, `calibrate_risk.py`): home 0.3255, care home 0.3255, work 0.2262, healthcare 2.966, school 0.4295, store 3.055, restaurant 1.756, gathering 1.635, church 1.591, recreation 2.035, car 1.799

## The old test: version 1's fit window

Every model fitted to the 9 weeks Sep 16 - Nov 17 and forecasting the 5 weeks from the order, Nov 18 - Dec 22 (`FIT_END=2020-11-18`: `run_experiment_fit1118.npz`, `xgb_fit1118.npz`); everything else as in the main run.

| model | Sanilac, 9 fitted weeks | Sanilac, 5 predicted weeks | Huron, 9 fitted weeks | Huron, 5 predicted weeks |
|---|---|---|---|---|
| agent model, Nov 18 schedules | 69 | 234 | 59 | 162 |
| agent model, fall schedules throughout | 69 | 333 | 59 | 213 |
| SEIR | 68 | 406 | 66 | 252 |
| XGBoost | - | 158 | - | 258 |
| reference: SEIR told the order (18% cut) | 68 | 203 | 66 | 180 |
| reference: SEIR with the same infections from outside | 67 | 380 | 63 | 237 |
| reference: the same, told the order | 67 | 196 | 63 | 172 |

## Without the infections from outside the county (version 2)

The people we do not simulate as infectious as the county's own workers at work or students at school at the time (`OUTSIDE=0`), as in version 2; everything else as in each test.

### The main test

`run_experiment_nooutside.npz`.

| model | Sanilac, 7 fitted weeks | Sanilac, 7 predicted weeks | Huron, 7 fitted weeks | Huron, 7 predicted weeks |
|---|---|---|---|---|
| agent model, Nov 18 schedules | 51 | 308 | 36 | 355 |
| agent model, fall schedules throughout | 51 | 297 | 36 | 336 |
| SEIR | 52 | 279 | 38 | 358 |
| XGBoost | - | 429 | - | 422 |
| reference: SEIR told the order (18% cut) | 52 | 304 | 38 | 396 |
| reference: SEIR with the same infections from outside | - | - | - | - |
| reference: the same, told the order | - | - | - | - |

### The old test

`run_experiment_nooutside_fit1118.npz`.

| model | Sanilac, 9 fitted weeks | Sanilac, 5 predicted weeks | Huron, 9 fitted weeks | Huron, 5 predicted weeks |
|---|---|---|---|---|
| agent model, Nov 18 schedules | 67 | 235 | 62 | 174 |
| agent model, fall schedules throughout | 67 | 328 | 62 | 237 |
| SEIR | 68 | 406 | 66 | 252 |
| XGBoost | - | 158 | - | 258 |
| reference: SEIR told the order (18% cut) | 68 | 203 | 66 | 180 |
| reference: SEIR with the same infections from outside | - | - | - | - |
| reference: the same, told the order | - | - | - | - |

## The season (tried, not kept)

Transmission in the agent model and SEIR following the season by a published amount (`src/season.py`, `SEASON=1`; Gavenčiak et al. 2022: 42.1% lower at the summer trough than on January 1), the same factor for both and nothing fitted; XGBoost has no season. Tried on Nov 20 as the main run after Wael's review and dropped on Nov 21 (PROJECT_HISTORY.md section 9); rerun with the infections from outside on Nov 25.

### The main test

As the main run, with the season (`run_experiment_season.npz`).

| model | Sanilac, 7 fitted weeks | Sanilac, 7 predicted weeks | Huron, 7 fitted weeks | Huron, 7 predicted weeks |
|---|---|---|---|---|
| agent model, Nov 18 schedules | 46 | 236 | 30 | 212 |
| agent model, fall schedules throughout | 46 | 265 | 30 | 209 |
| SEIR | 45 | 644 | 33 | 273 |
| XGBoost | - | 429 | - | 422 |
| reference: SEIR told the order (18% cut) | 45 | 294 | 33 | 249 |
| reference: SEIR with the same infections from outside | 45 | 467 | 32 | 240 |
| reference: the same, told the order | 45 | 231 | 32 | 260 |

### The old test

As the old test, with the season (`run_experiment_season_fit1118.npz`).

| model | Sanilac, 9 fitted weeks | Sanilac, 5 predicted weeks | Huron, 9 fitted weeks | Huron, 5 predicted weeks |
|---|---|---|---|---|
| agent model, Nov 18 schedules | 62 | 509 | 50 | 377 |
| agent model, fall schedules throughout | 62 | 713 | 50 | 520 |
| SEIR | 59 | 1089 | 52 | 801 |
| XGBoost | - | 158 | - | 258 |
| reference: SEIR told the order (18% cut) | 59 | 513 | 52 | 342 |
| reference: SEIR with the same infections from outside | 61 | 906 | 51 | 667 |
| reference: the same, told the order | 61 | 431 | 51 | 285 |

## Checks

Each check changes one thing and keeps everything else as in the main run.

### Who and how many are infected at the start (only the multiplier refitted) (`src/check_start.py`)

```
Sanilac: number infected at the start (main run: 36, from the data); only the transmission level refitted
agent model                   start  multiplier    fit   forecast, no change  forecast, Nov 18  order effect   runs
start 2                           2       1.834     38                   256               213        -11.5%    100
start 4                           4       1.782     39                   244               213        -12.0%    100
start 8                           8       1.776     42                   242               206        -12.1%    100
start 16                         16       1.726     45                   234               217        -12.4%    100
start 32                         32       1.538     50                   289               302        -10.0%    100
from the data (main run)         36       1.583     52                   252               262        -10.5%    100
start 64                         64       1.410     59                   333               347         -8.9%    100
young adults (20-29)             36       1.538     52                   278               291         -9.7%    100

SEIR                          start    rate/day    fit              forecast
start 2                           2      0.3211     21                  2859
start 4                           4      0.2922     26                  1918
start 8                           8      0.2640     32                  1077
start 16                         16      0.2363     40                   481
start 32                         32      0.2084     50                   270
from the data (main run)         36      0.2036     52                   279
start 64                         64      0.1792     63                   381
```

```
Huron: number infected at the start (main run: 36, from the data); only the transmission level refitted
agent model                   start  multiplier    fit   forecast, no change  forecast, Nov 18  order effect   runs
start 2                           2       1.829     28                   193               181        -11.8%    100
start 4                           4       1.726     29                   222               234         -9.2%    100
start 8                           8       1.677     30                   232               254        -10.4%    100
start 16                         16       1.629     31                   247               270        -10.2%    100
start 32                         32       1.494     33                   315               333         -8.9%    100
from the data (main run)         36       1.494     35                   308               329         -9.5%    100
start 64                         64       1.331     40                   380               392         -7.9%    100
young adults (20-29)             36       1.494     35                   303               323         -8.9%    100

SEIR                          start    rate/day    fit              forecast
start 2                           2      0.3064     23                  1682
start 4                           4      0.2779     24                   993
start 8                           8      0.2501     27                   461
start 16                         16      0.2227     31                   235
start 32                         32      0.1951     37                   336
from the data (main run)         36      0.1903     38                   358
start 64                         64      0.1657     46                   446
```

### SEIR with all four of its numbers fitted (`src/check_seir_params.py`)

```
Sanilac: SEIR, one number fitted (start 36 from the data, periods fixed at 3 and 6.6 days): fit 52.0, forecast 279
Sanilac: SEIR, all four fitted: fit 14.4 (72% better), latent 7.0 d, infectious 14.0 d, start 0.2, R0 6.03, forecast 5884   <- periods at the edge of the allowed range
```

```
Huron: SEIR, one number fitted (start 36 from the data, periods fixed at 3 and 6.8 days): fit 38.1, forecast 358
Huron: SEIR, all four fitted: fit 20.8 (45% better), latent 7.0 d, infectious 14.0 d, start 0.2, R0 5.97, forecast 4321   <- periods at the edge of the allowed range
```

### Separate risks for homes and for everywhere else (`src/check_place_split.py`)

```
Sanilac: fit error on the 7 fitted weeks; rows: homes, columns: everywhere else (times the fitted multiplier 1.5827); start 36; the middle point is the main fit
            0.5   0.71    1.0   1.41    2.0
   0.5       80     72     53    107    671
  0.71       78     68     52    135    766
   1.0       75     64     52    183    902
  1.41       70     60     61    259   1182
   2.0       68     58     93    356   1528
best fit 52; splits within 25% of it:
   homes x1.0, everywhere else x1.0: fit 52, forecast with the Nov 18 schedules 262
   homes x0.71, everywhere else x1.0: fit 52, forecast with the Nov 18 schedules 319
   homes x0.5, everywhere else x1.0: fit 53, forecast with the Nov 18 schedules 362
   homes x2.0, everywhere else x0.71: fit 58, forecast with the Nov 18 schedules 348
   homes x1.41, everywhere else x0.71: fit 60, forecast with the Nov 18 schedules 397
   homes x1.41, everywhere else x1.0: fit 61, forecast with the Nov 18 schedules 201
   homes x1.0, everywhere else x0.71: fit 64, forecast with the Nov 18 schedules 428
```

```
Huron: fit error on the 7 fitted weeks; rows: homes, columns: everywhere else (times the fitted multiplier 1.4938); start 36; the middle point is the main fit
            0.5   0.71    1.0   1.41    2.0
   0.5       59     53     36     92    597
  0.71       58     50     35    111    702
   1.0       55     46     35    146    820
  1.41       50     42     42    195    984
   2.0       46     39     60    271   1187
best fit 35; splits within 25% of it:
   homes x0.71, everywhere else x1.0: fit 35, forecast with the Nov 18 schedules 362
   homes x1.0, everywhere else x1.0: fit 35, forecast with the Nov 18 schedules 329
   homes x0.5, everywhere else x1.0: fit 36, forecast with the Nov 18 schedules 397
   homes x2.0, everywhere else x0.71: fit 39, forecast with the Nov 18 schedules 417
   homes x1.41, everywhere else x0.71: fit 42, forecast with the Nov 18 schedules 438
   homes x1.41, everywhere else x1.0: fit 42, forecast with the Nov 18 schedules 273
```

### Each place's attack rate at the fitted multiplier (`src/check_sar.py`)

```
Sanilac: SAR of each place at the fitted multiplier 1.5827
place           measured (95% range)  multiplier 1   fitted
home            21.1% (17.4%-24.8%)       21.1%    28.8%   above
work             1.9% (0.0%-3.9%)        1.9%     3.0%   inside
healthcare       3.6% (1.0%-6.9%)        3.6%     5.2%   inside
gathering        5.9% (3.8%-8.1%)        5.9%     8.9%   above
restaurant       1.2% (0.3%-2.1%)        1.2%     1.9%   inside
store            1.2% (0.3%-2.1%)        1.2%     1.9%   inside
church           1.2% (0.3%-2.1%)        1.2%     1.9%   inside
recreation       1.2% (0.3%-2.1%)        1.2%     1.9%   inside
car              5.0% (0.3%-9.8%)        5.0%     7.4%   inside
school           0.7% (0.3%-1.6%)        0.7%     1.1%   inside
```

```
Huron: SAR of each place at the fitted multiplier 1.4938
place           measured (95% range)  multiplier 1   fitted
home            21.1% (17.4%-24.8%)       21.1%    27.9%   above
work             1.9% (0.0%-3.9%)        1.9%     2.8%   inside
healthcare       3.6% (1.0%-6.9%)        3.6%     5.0%   inside
gathering        5.9% (3.8%-8.1%)        5.9%     8.5%   above
restaurant       1.2% (0.3%-2.1%)        1.2%     1.8%   inside
store            1.2% (0.3%-2.1%)        1.2%     1.8%   inside
church           1.2% (0.3%-2.1%)        1.2%     1.8%   inside
recreation       1.2% (0.3%-2.1%)        1.2%     1.8%   inside
car              5.0% (0.3%-9.8%)        5.0%     7.1%   inside
school           0.7% (0.3%-1.6%)        0.7%     1.0%   inside
```

### Fitting on a log scale instead of least squares on weekly infections (`src/check_fit_scale.py`)

```
Sanilac: fitting criterion (start 36 from the data; fit and forecast errors on the usual scale)
criterion       model                     fitted   fit  forecast  forecast, Nov 18  order effect  runs
least squares   SEIR                      0.2036    52       279
least squares   SEIR told the order       0.2036    52       304
least squares   agent model               1.5827    52       252               262        -10.5%   100
log scale       SEIR                      0.1733    68       466
log scale       SEIR told the order       0.1733    68       479
log scale       agent model               1.1225    69       446               451         -5.8%   100
```

```
Huron: fitting criterion (start 36 from the data; fit and forecast errors on the usual scale)
criterion       model                     fitted   fit  forecast  forecast, Nov 18  order effect  runs
least squares   SEIR                      0.1903    38       358
least squares   SEIR told the order       0.1903    38       396
least squares   agent model               1.4938    35       308               329         -9.5%   100
log scale       SEIR                      0.1723    44       460
log scale       SEIR told the order       0.1723    44       475
log scale       agent model               1.2562    43       424               432         -7.4%   100
```

